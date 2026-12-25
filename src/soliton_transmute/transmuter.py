"""Streaming layer-by-layer checkpoint transmuter (Qwen3.5/3.8 -> Soliton-Core).

Loads ONE layer at a time on GPU 1 under ``sysguard.CandadoGPU(gpu_id=1)``, computes
activation covariance and reference outputs on calibration sequences, applies the
exact mathematical transmutation operators, verifies per-layer ``cos(y_orig, y_conv)``
and MSE, writes sharded safetensors + ``model.safetensors.index.json`` + ``config.json``
+ ``transmute_report.json``, and emits linear ``@@TP hecho=l total=L unidad=capas`` progress.
"""

from __future__ import annotations

import gc
import json
import pathlib
import shutil
import time
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from soliton_transmute import sysguard
from soliton_transmute.config import (
    CheckpointInfo,
    SolitonCoreConfig,
    TransmuteRecipe,
    inspect_qwen_checkpoint,
)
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
from soliton_transmute.operators.vocab_and_slice import (
    compute_block_influence,
    prune_vocab_and_tie_readout,
)

DEFAULT_CALIB_TEXTS: list[str] = [
    (
        "In numerical linear algebra, the Cholesky decomposition of a Hermitian positive-definite "
        "matrix A produces a lower-triangular matrix L such that A = L L^T. When computing an "
        "activation-aware singular value decomposition of a weight matrix W under input covariance "
        "Sigma_x, whitening by L_x yields the exact Frobenius-optimal low-rank projection in activation space."
    ),
    (
        "def chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64):\n"
        "    # Compute causal relative decays exp(G_i - G_j) strictly in (0, 1] without inverting D_c\n"
        "    cum_g = g.cumsum(dim=-1)\n"
        "    rel = (cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)).tril().exp()\n"
        "    return rel\n"
    ),
    (
        "El desarrollo de arquitecturas hibridas que combinan recurrencia lineal de estado finito "
        "con bloques dispersos de atencion latente permite escalar el contexto a millones de tokens "
        "sin colapsar la memoria de video disponible en aceleradores de 24 gigabytes."
    ),
    (
        "Consider a nonlinear dispersive partial differential equation such as the cubic-quintic "
        "complex Ginzburg-Landau equation. Solitary wave solutions persist when linear damping, "
        "cubic amplification, and quintic saturation balance inside a strictly monotone spectral window."
    ),
    (
        "SQL query optimization relies on selectivity estimation, index intersection, hash joins, "
        "and predicate pushdown. Given a table events(id BIGINT, ts TIMESTAMP, payload JSONB), "
        "partitioning by range on ts accelerates window aggregations by orders of magnitude."
    ),
    (
        "In quantum mechanics and Lie group theory, block-diagonal SO(2) gauge transformations "
        "preserve Euclidean inner products identically. Accumulating phase increments modulo 2*pi "
        "in double precision at chunk boundaries prevents catastrophic ULP drift over long horizons."
    ),
    (
        "A distributed consensus protocol such as Raft separates leader election, log replication, "
        "and safety invariants. Followers reject AppendEntries RPCs whose previous log index and "
        "term do not match their local state machine."
    ),
    (
        "Resumen tecnico: la compresion conjunta de claves sin posicion y valores mediante SVD "
        "ponderada por activaciones mantiene intactas las dimensiones rotatorias MRoPE, evitando "
        "degradacion posicional en ventanas largas mientras reduce el cache KV en mas de tres veces."
    ),
]


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _str_to_dtype(name: str) -> torch.dtype:
    low = name.lower()
    if low in ("bf16", "bfloat16"):
        return torch.bfloat16
    if low in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def _zero_centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * (1.0 + weight.float())).to(x.dtype)


class StreamingShardReader:
    """Lazy safetensors reader that loads only the requested tensors from disk."""

    def __init__(self, model_dir: str | pathlib.Path, weight_map: dict[str, str]) -> None:
        self.model_dir = pathlib.Path(model_dir)
        self.weight_map = weight_map
        self._handles: dict[str, Any] = {}

    def _get_handle(self, shard_name: str) -> Any:
        if shard_name not in self._handles:
            # Keep at most 2 shards open simultaneously to stay lightweight on 27B
            if len(self._handles) >= 2:
                old_key = next(iter(self._handles))
                self._handles.pop(old_key)
            self._handles[shard_name] = safe_open(
                str(self.model_dir / shard_name),
                framework="pt",
                device="cpu",
            )
        return self._handles[shard_name]

    def has_key(self, key: str) -> bool:
        return key in self.weight_map

    def get_tensor(self, key: str, device: str | torch.device = "cpu") -> torch.Tensor:
        shard = self.weight_map[key]
        t = self._get_handle(shard).get_tensor(key)
        return t.to(device=device) if str(device) != "cpu" else t

    def load_layer_tensors(
        self,
        layers_prefix: str,
        layer_idx: int,
        device: str | torch.device = "cpu",
    ) -> dict[str, torch.Tensor]:
        prefix = f"{layers_prefix}{layer_idx}."
        out: dict[str, torch.Tensor] = {}
        for k in self.weight_map:
            if k.startswith(prefix):
                local = k[len(prefix) :]
                out[local] = self.get_tensor(k, device=device)
        return out

    def close(self) -> None:
        self._handles.clear()


def tokenize_calibration_texts(
    src_dir: str | pathlib.Path,
    texts: list[str],
    *,
    seq_len: int = 128,
    max_seqs: int = 8,
    vocab_size: int = 248320,
) -> torch.Tensor:
    """Tokenize calibration texts into a fixed ``(B, seq_len)`` LongTensor."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True, trust_remote_code=False)
        all_ids: list[int] = []
        eos = tok.eos_token_id if tok.eos_token_id is not None else 0
        for txt in texts:
            ids = tok.encode(txt, add_special_tokens=False)
            all_ids.extend(ids)
            all_ids.append(eos)
        needed = seq_len * max_seqs
        if not all_ids:
            all_ids = list(range(100, 100 + needed))
        while len(all_ids) < needed:
            all_ids.extend(all_ids[: needed - len(all_ids)])
        t = torch.tensor(all_ids[:needed], dtype=torch.long).reshape(max_seqs, seq_len)
        return t
    except Exception:  # noqa: BLE001
        gen = torch.Generator().manual_seed(1234)
        return torch.randint(10, min(vocab_size, 32000), (max_seqs, seq_len), generator=gen, dtype=torch.long)


def _copy_tokenizer_and_aux_files(src_dir: pathlib.Path, dst_dir: pathlib.Path) -> None:
    aux_names = (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
    )
    for name in aux_names:
        s = src_dir / name
        if s.is_file():
            shutil.copy2(s, dst_dir / name)


def _cosine_and_mse(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    mse = float(F.mse_loss(bf, af).item())
    return cos, mse


def convert_checkpoint(
    src_dir: str | pathlib.Path,
    dst_dir: str | pathlib.Path,
    recipe: TransmuteRecipe | None = None,
    calib_texts: list[str] | None = None,
    *,
    device: str = "cuda:0",
    gpu_id: int | None = 1,
    manage_gpu_lock: bool = True,
    emit_tp: bool = True,
    calib_num_seqs: int = 6,
) -> dict[str, Any]:
    """Stream-convert a Qwen3.5/Qwen3.8 checkpoint into a Soliton-Core checkpoint.

    Loads 1 layer at a time on GPU 1 (wrapped in ``sysguard.CandadoGPU(gpu_id=1)`` when
    ``manage_gpu_lock=True``), computes calibration activations/covariances, applies
    Solitonic-GDN / TransMLA / Solitonic-MoE transmutation, verifies per-layer
    ``cos(y_orig, y_conv)`` and MSE, and exports sharded safetensors + ``config.json``
    + ``transmute_report.json``.
    """
    t0 = time.monotonic()
    src = pathlib.Path(src_dir)
    dst = pathlib.Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    ckpt: CheckpointInfo = inspect_qwen_checkpoint(src)
    if recipe is None:
        recipe = TransmuteRecipe.profile_bridge(ckpt)

    soliton_cfg = SolitonCoreConfig.from_checkpoint_and_recipe(ckpt, recipe)
    save_dtype = _str_to_dtype(recipe.save_dtype)

    texts = calib_texts if calib_texts is not None else DEFAULT_CALIB_TEXTS
    calib_ids = tokenize_calibration_texts(
        src,
        texts,
        seq_len=recipe.calib_seq_len,
        max_seqs=calib_num_seqs,
        vocab_size=ckpt.vocab_size,
    )

    lock_ctx = (
        sysguard.CandadoGPU(gpu_id, "soliton_transmute_convert", min_vram_gb=4.0, min_ram_gb=8.0, min_disk_gb=20.0)
        if (manage_gpu_lock and gpu_id is not None and device.startswith("cuda"))
        else nullcontext()
    )

    reader = StreamingShardReader(src, ckpt.weight_map)
    weight_map_out: dict[str, str] = {}
    layer_reports: list[dict[str, Any]] = []
    swa_zone1_set = set(soliton_cfg.swa_zone1_layers)
    rope_theta = float(ckpt.rope_parameters.get("rope_theta", 10000000.0))
    mrope_sec = ckpt.rope_parameters.get("mrope_section")

    with lock_ctx:
        run_device = torch.device(device if (torch.cuda.is_available() or not device.startswith("cuda")) else "cpu")
        compute_dtype = torch.bfloat16 if (run_device.type == "cuda" and save_dtype == torch.bfloat16) else torch.float32

        # 1. Embed calibration tokens
        embed_key = f"{ckpt.key_prefix}embed_tokens.weight"
        embed_weight = reader.get_tensor(embed_key, device="cpu")
        with torch.no_grad():
            h_cur = F.embedding(calib_ids, embed_weight).to(dtype=compute_dtype)  # kept on CPU between layers

        # 2. Stream layer by layer
        num_layers = ckpt.num_hidden_layers
        for layer_idx in range(num_layers):
            lt = ckpt.layer_types[layer_idx]
            raw_layer = reader.load_layer_tensors(ckpt.layers_prefix, layer_idx, device=run_device)
            # Cast compute tensors to compute_dtype (preserve fp32 A_log / dt_bias if needed)
            h_gpu = h_cur.to(device=run_device, dtype=compute_dtype)

            in_ln_w = raw_layer["input_layernorm.weight"].to(device=run_device, dtype=compute_dtype)
            post_ln_w = raw_layer["post_attention_layernorm.weight"].to(device=run_device, dtype=compute_dtype)

            with torch.no_grad():
                x_attn = _zero_centered_rmsnorm(h_gpu, in_ln_w, ckpt.rms_norm_eps)
                x_attn_2d = x_attn.reshape(-1, ckpt.hidden_size).to(torch.float64)
                cov_x_attn = (x_attn_2d.transpose(0, 1) @ x_attn_2d) / float(max(1, x_attn_2d.shape[0]))

            layer_out_tensors: dict[str, torch.Tensor] = {
                f"model.layers.{layer_idx}.input_layernorm.weight": raw_layer["input_layernorm.weight"].to(save_dtype).cpu(),
                f"model.layers.{layer_idx}.post_attention_layernorm.weight": raw_layer["post_attention_layernorm.weight"].to(save_dtype).cpu(),
            }

            if lt == "linear_attention":
                sub_w = {
                    k[len("linear_attn.") :]: v.to(device=run_device, dtype=compute_dtype)
                    for k, v in raw_layer.items()
                    if k.startswith("linear_attn.")
                }
                with torch.no_grad():
                    y_mixer_orig = qwen_gdn_reference_forward(
                        sub_w,
                        x_attn,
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
                gdn_mod.eval()
                with torch.no_grad():
                    y_mixer_conv = gdn_mod(x_attn)
                    mixer_cos, mixer_mse = _cosine_and_mse(y_mixer_orig, y_mixer_conv)

                for pk, pv in gdn_mod.state_dict().items():
                    t_save = pv.detach().cpu()
                    if t_save.is_floating_point():
                        t_save = t_save.to(save_dtype)
                    layer_out_tensors[f"model.layers.{layer_idx}.linear_attn.{pk}"] = t_save
                del gdn_mod, sub_w

            elif lt == "full_attention":
                sub_w = {
                    k[len("self_attn.") :]: v.to(device=run_device, dtype=compute_dtype)
                    for k, v in raw_layer.items()
                    if k.startswith("self_attn.")
                }
                swa_win = recipe.swa_window if layer_idx in swa_zone1_set else None
                with torch.no_grad():
                    y_mixer_orig = qwen_full_attn_reference_forward(
                        sub_w,
                        x_attn,
                        num_heads=ckpt.num_attention_heads,
                        num_kv_heads=ckpt.num_key_value_heads,
                        head_dim=ckpt.head_dim,
                        partial_rotary_factor=ckpt.partial_rotary_factor,
                        rope_theta=rope_theta,
                        mrope_section=mrope_sec,
                        attn_output_gate=ckpt.attn_output_gate,
                        rms_norm_eps=ckpt.rms_norm_eps,
                        swa_window=None,  # compare against unmodified full attention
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
                mla_mod.eval()
                with torch.no_grad():
                    y_mixer_conv = mla_mod(x_attn)
                    mixer_cos, mixer_mse = _cosine_and_mse(y_mixer_orig, y_mixer_conv)

                for pk, pv in mla_mod.state_dict().items():
                    t_save = pv.detach().cpu()
                    if t_save.is_floating_point():
                        t_save = t_save.to(save_dtype)
                    layer_out_tensors[f"model.layers.{layer_idx}.self_attn.{pk}"] = t_save
                del mla_mod, sub_w
            else:
                raise ValueError(f"Unknown layer_type '{lt}' at layer {layer_idx}")

            # Residual + MLP
            with torch.no_grad():
                h_mid = h_gpu + y_mixer_orig
                x_mlp = _zero_centered_rmsnorm(h_mid, post_ln_w, ckpt.rms_norm_eps)
                mlp_w = {
                    k[len("mlp.") :]: v.to(device=run_device, dtype=compute_dtype)
                    for k, v in raw_layer.items()
                    if k.startswith("mlp.")
                }
                y_mlp_orig = swiglu_mlp_reference_forward(mlp_w, x_mlp)

            if recipe.moe_enabled:
                moe_mod, mlp_meta = transmute_mlp_to_solitonic_moe(mlp_w, x_mlp, recipe)
                moe_mod.eval()
                with torch.no_grad():
                    y_mlp_conv = moe_mod(x_mlp)
                    mlp_cos, mlp_mse = _cosine_and_mse(y_mlp_orig, y_mlp_conv)
                for pk, pv in moe_mod.state_dict().items():
                    t_save = pv.detach().cpu()
                    if t_save.is_floating_point():
                        t_save = t_save.to(save_dtype)
                    layer_out_tensors[f"model.layers.{layer_idx}.mlp.{pk}"] = t_save
                del moe_mod
            else:
                mlp_cos, mlp_mse = 1.0, 0.0
                mlp_meta = {"moe_enabled": False}
                for mk, mv in mlp_w.items():
                    layer_out_tensors[f"model.layers.{layer_idx}.mlp.{mk}"] = mv.detach().to(save_dtype).cpu()

            with torch.no_grad():
                h_next = h_mid + y_mlp_orig
                bi_l = compute_block_influence(h_gpu, h_next)
                h_cur = h_next.cpu()

            # Write single-layer safetensors shard
            shard_name = f"layer_{layer_idx:03d}.safetensors"
            save_file(layer_out_tensors, str(dst / shard_name))
            for tk in layer_out_tensors:
                weight_map_out[tk] = shard_name

            rep_item = {
                "layer_idx": layer_idx,
                "layer_type": lt,
                "mixer_cos": round(mixer_cos, 6),
                "mixer_mse": float(f"{mixer_mse:.6e}"),
                "mlp_cos": round(mlp_cos, 6),
                "mlp_mse": float(f"{mlp_mse:.6e}"),
                "block_influence": round(bi_l, 6),
                "mixer_meta": mixer_meta,
                "mlp_meta": mlp_meta,
            }
            layer_reports.append(rep_item)

            # Release layer GPU memory cleanly
            del raw_layer, h_gpu, x_attn, x_attn_2d, cov_x_attn, y_mixer_orig, y_mixer_conv
            del h_mid, x_mlp, mlp_w, y_mlp_orig, h_next, layer_out_tensors
            if run_device.type == "cuda":
                torch.cuda.empty_cache()

            if emit_tp:
                _tp(
                    f'hecho={layer_idx + 1} total={num_layers} unidad=capas '
                    f'detalle="L{layer_idx:02d} {lt[:4]} mix_cos={mixer_cos:.4f} mlp_cos={mlp_cos:.4f} BI={bi_l:.3f}"'
                )

        # 3. Export embed_tokens, final norm, and lm_head / readout adapter
        norm_key = f"{ckpt.key_prefix}norm.weight"
        norm_w = reader.get_tensor(norm_key, device="cpu").to(save_dtype)

        lm_head_w = None
        if reader.has_key("lm_head.weight"):
            lm_head_w = reader.get_tensor("lm_head.weight", device="cpu")
        elif reader.has_key(f"{ckpt.key_prefix}lm_head.weight"):
            lm_head_w = reader.get_tensor(f"{ckpt.key_prefix}lm_head.weight", device="cpu")

        aux_tensors: dict[str, torch.Tensor] = {
            "model.norm.weight": norm_w,
        }
        vocab_meta: dict[str, Any] = {"vocab_pruned": False, "readout_adapter": False}

        if recipe.vocab_active_ids is not None or recipe.readout_adapter_rank is not None:
            e_act, adapter, v_meta = prune_vocab_and_tie_readout(
                embed_weight.to(run_device),
                lm_head_w.to(run_device) if lm_head_w is not None else None,
                active_ids=recipe.vocab_active_ids,
                adapter_rank=recipe.readout_adapter_rank or 128,
            )
            aux_tensors["model.embed_tokens.weight"] = e_act.to(save_dtype).cpu()
            aux_tensors["readout_adapter.A_out"] = adapter.A_out.detach().to(save_dtype).cpu()
            aux_tensors["readout_adapter.B_out"] = adapter.B_out.detach().to(save_dtype).cpu()
            vocab_meta = {"vocab_pruned": recipe.vocab_active_ids is not None, "readout_adapter": True, **v_meta}
        else:
            aux_tensors["model.embed_tokens.weight"] = embed_weight.to(save_dtype).cpu()
            if (not soliton_cfg.tie_word_embeddings) and lm_head_w is not None:
                aux_tensors["lm_head.weight"] = lm_head_w.to(save_dtype).cpu()

        aux_shard = "embed_and_head.safetensors"
        save_file(aux_tensors, str(dst / aux_shard))
        for tk in aux_tensors:
            weight_map_out[tk] = aux_shard

    reader.close()
    gc.collect()

    # Write model.safetensors.index.json, config.json, tokenizer files, transmute_report.json
    total_bytes = sum((dst / s).stat().st_size for s in set(weight_map_out.values()))
    index_data = {
        "metadata": {"total_size": total_bytes, "format": "pt"},
        "weight_map": weight_map_out,
    }
    (dst / "model.safetensors.index.json").write_text(json.dumps(index_data, indent=2), encoding="utf-8")
    soliton_cfg.save_pretrained(dst)
    _copy_tokenizer_and_aux_files(src, dst)

    gdn_cos_list = [r["mixer_cos"] for r in layer_reports if r["layer_type"] == "linear_attention"]
    mla_cos_list = [r["mixer_cos"] for r in layer_reports if r["layer_type"] == "full_attention"]
    mla_ret_list = [
        r["mixer_meta"]["retained_energy"]
        for r in layer_reports
        if r["layer_type"] == "full_attention" and "retained_energy" in r["mixer_meta"]
    ]
    mlp_cos_list = [r["mlp_cos"] for r in layer_reports]

    report = {
        "source_dir": str(src),
        "output_dir": str(dst),
        "profile": recipe.profile,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "checkpoint_summary": ckpt.summary_dict(),
        "recipe": recipe.to_dict(),
        "vocab_meta": vocab_meta,
        "aggregate": {
            "mean_gdn_cos": round(sum(gdn_cos_list) / max(1, len(gdn_cos_list)), 6),
            "min_gdn_cos": round(min(gdn_cos_list), 6) if gdn_cos_list else 1.0,
            "mean_mla_cos": round(sum(mla_cos_list) / max(1, len(mla_cos_list)), 6),
            "min_mla_cos": round(min(mla_cos_list), 6) if mla_cos_list else 1.0,
            "mean_mla_retained_energy": round(sum(mla_ret_list) / max(1, len(mla_ret_list)), 6),
            "mean_mlp_cos": round(sum(mlp_cos_list) / max(1, len(mlp_cos_list)), 6),
            "min_mlp_cos": round(min(mlp_cos_list), 6) if mlp_cos_list else 1.0,
            "total_checkpoint_gb": round(total_bytes / 1e9, 4),
        },
        "layers": layer_reports,
    }
    (dst / "transmute_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
