"""Soliton-Core PyTorch model and vLLM-IdiotSavant out-of-tree plugin bridge.

Provides:
  - ``SolitonCoreModel`` & ``SolitonCoreForCausalLM``: clean PyTorch/safetensors runtime
    loading any checkpoint exported by ``soliton_transmute.transmuter``.
  - ``VllmSolitonCoreForCausalLM``: vLLM-compatible ``nn.Module`` adapter with
    ``forward(input_ids, positions, ...)``, ``compute_logits(hidden_states)``, and
    ``load_weights(weights)``.
  - ``register_soliton_core_in_vllm()``: registers ``SolitonCoreForCausalLM`` into
    ``vllm.model_executor.models.ModelRegistry`` out-of-tree (never touching
    ``vllm-idiotsavant`` files).
  - ``verify_vllm_forward()``: verifies vLLM registry integration and executes a
    forward-pass sanity check returning logits, top-1 predictions, and finiteness metrics.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from soliton_transmute.config import SolitonCoreConfig
from soliton_transmute.operators.moefication import SolitonicMoEFFN
from soliton_transmute.operators.solitonic_gdn import SolitonicGDNLayer
from soliton_transmute.operators.trans_mla import TransMLAAttention, ZeroCenteredRMSNorm
from soliton_transmute.operators.vocab_and_slice import ReadoutResidualAdapter


class SolitonSwiGLUMLP(nn.Module):
    """Dense SwiGLU MLP used when ``config.moe_enabled`` is False."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SolitonDecoderLayer(nn.Module):
    """Single hybrid Soliton-Core decoder layer (Solitonic-GDN or TransMLA + MoE/MLP)."""

    def __init__(self, config: SolitonCoreConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]

        self.input_layernorm = ZeroCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if self.layer_type == "linear_attention":
            self.linear_attn: SolitonicGDNLayer | None = SolitonicGDNLayer(
                hidden_size=config.hidden_size,
                num_k_heads=config.linear_num_key_heads,
                num_v_heads=config.linear_num_value_heads,
                head_k_dim=config.linear_key_head_dim,
                head_v_dim=config.linear_value_head_dim,
                conv_kernel_size=config.linear_conv_kernel_dim,
                rms_norm_eps=config.rms_norm_eps,
                so2_rank=config.gdn_so2_rank,
                chunk_size=config.gdn_chunk_size,
                bbp_rank=config.gdn_bbp_rank,
                gl_gamma=config.gdn_gl_gamma,
                gl_kappa=config.gdn_gl_kappa,
                gl_mu=config.gdn_gl_mu,
                gl_alpha_floor=config.gdn_gl_alpha_floor,
                gl_strength_init=config.gdn_gl_strength_init,
                darboux_slots=config.gdn_darboux_slots,
                darboux_ema=config.gdn_darboux_ema,
                z_svd_rank=config.gdn_z_svd_rank,
                use_hadamard_state=config.gdn_use_hadamard_state,
            )
            self.self_attn: TransMLAAttention | None = None
        elif self.layer_type == "full_attention":
            swa_win = config.swa_window if layer_idx in set(config.swa_zone1_layers) else None
            rope_theta = float(config.rope_parameters.get("rope_theta", 10000000.0))
            mrope_sec = config.rope_parameters.get("mrope_section")
            self.self_attn = TransMLAAttention(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                c_kv_dim=config.mla_c_kv_dim,
                partial_rotary_factor=config.partial_rotary_factor,
                rope_theta=rope_theta,
                mrope_section=mrope_sec,
                attn_output_gate=config.attn_output_gate,
                rms_norm_eps=config.rms_norm_eps,
                swa_window=swa_win,
            )
            self.linear_attn = None
        else:
            raise ValueError(f"Unsupported layer_type '{self.layer_type}' at layer {layer_idx}")

        if config.moe_enabled:
            self.mlp: nn.Module = SolitonicMoEFFN(
                hidden_size=config.hidden_size,
                shared_dim=config.moe_shared_dim,
                num_experts=config.moe_num_experts,
                expert_dim=config.moe_expert_dim,
                top_k=config.moe_top_k,
                router_temp=config.moe_router_temp,
            )
        else:
            self.mlp = SolitonSwiGLUMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        if self.linear_attn is not None:
            mixer_out = self.linear_attn(h)
        else:
            assert self.self_attn is not None
            mixer_out = self.self_attn(h, position_ids=position_ids)
        hidden_states = residual + mixer_out

        residual = hidden_states
        h_mlp = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(h_mlp)
        return hidden_states


class SolitonCoreModel(nn.Module):
    """Backbone transformer of Soliton-Core."""

    def __init__(self, config: SolitonCoreConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [SolitonDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = ZeroCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        return_hidden_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if inputs_embeds is None:
            assert input_ids is not None
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds

        if hidden_states.ndim == 2:
            hidden_states = hidden_states.unsqueeze(0)
            squeezed = True
        else:
            squeezed = False

        b, seq_len, _ = hidden_states.shape
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0).expand(b, -1)
        elif position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0).expand(b, -1)

        all_hidden: list[torch.Tensor] = []
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_ids=position_ids)
            if return_hidden_states:
                all_hidden.append(hidden_states)

        hidden_states = self.norm(hidden_states)
        if squeezed:
            hidden_states = hidden_states.squeeze(0)
        if return_hidden_states:
            return hidden_states, all_hidden
        return hidden_states


def _load_safetensors_dir(ckpt_dir: pathlib.Path, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Load all safetensors shards from ``ckpt_dir`` into a single state dict."""
    idx_path = ckpt_dir / "model.safetensors.index.json"
    state_dict: dict[str, torch.Tensor] = {}
    if idx_path.is_file():
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        shards = sorted(set(data.get("weight_map", {}).values()))
        for shard in shards:
            state_dict.update(load_file(str(ckpt_dir / shard), device=device))
        return state_dict

    single = ckpt_dir / "model.safetensors"
    if single.is_file():
        return load_file(str(single), device=device)

    for sf in sorted(ckpt_dir.glob("*.safetensors")):
        state_dict.update(load_file(str(sf), device=device))
    return state_dict


class SolitonCoreForCausalLM(nn.Module):
    """Causal LM wrapper for Soliton-Core with safetensors loading and greedy generation."""

    def __init__(self, config: SolitonCoreConfig) -> None:
        super().__init__()
        self.config = config
        self.model = SolitonCoreModel(config)

        if config.readout_adapter_rank is not None:
            self.readout_adapter: ReadoutResidualAdapter | None = ReadoutResidualAdapter(
                config.hidden_size, config.readout_adapter_rank
            )
            self.lm_head: nn.Linear | None = None
        elif config.tie_word_embeddings:
            self.readout_adapter = None
            self.lm_head = None
        else:
            self.readout_adapter = None
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.readout_adapter is not None:
            return self.readout_adapter(hidden_states, self.model.embed_tokens.weight)
        if self.lm_head is not None:
            return self.lm_head(hidden_states)
        return F.linear(hidden_states, self.model.embed_tokens.weight)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        logits = self.compute_logits(hidden)
        if return_hidden:
            return logits, hidden
        return logits

    @classmethod
    def from_pretrained(
        cls,
        ckpt_dir: str | pathlib.Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> "SolitonCoreForCausalLM":
        path = pathlib.Path(ckpt_dir)
        config = SolitonCoreConfig.from_pretrained(path)
        model = cls(config)
        sd = _load_safetensors_dir(path, device="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # Filter expected non-persistent buffers if any
        real_missing = [k for k in missing if not k.endswith("._gl_enabled_step0")]
        if real_missing:
            raise RuntimeError(f"Missing keys loading SolitonCore checkpoint {path}: {real_missing[:10]}")
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading SolitonCore checkpoint {path}: {unexpected[:10]}")
        target_dtype = dtype
        if target_dtype is None:
            target_dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float32
        model = model.to(device=device, dtype=target_dtype)
        return model


# ---------------------------------------------------------------------------
# vLLM-IdiotSavant Out-of-Tree Model Plugin
# ---------------------------------------------------------------------------


class VllmSolitonCoreForCausalLM(nn.Module):
    """vLLM-compatible ``nn.Module`` plugin for ``SolitonCoreForCausalLM``.

    Designed to register cleanly into ``vllm.model_executor.models.ModelRegistry``
    without modifying any file inside ``vllm-idiotsavant``.
    """

    def __init__(self, *, vllm_config: Any = None, prefix: str = "", soliton_config: SolitonCoreConfig | None = None) -> None:
        super().__init__()
        if soliton_config is not None:
            cfg = soliton_config
        elif vllm_config is not None:
            hf_cfg = getattr(vllm_config.model_config, "hf_config", None)
            if hf_cfg is not None and hasattr(hf_cfg, "to_dict"):
                cfg = SolitonCoreConfig.from_dict(hf_cfg.to_dict())
            else:
                model_path = getattr(vllm_config.model_config, "model", None)
                if model_path is None:
                    raise ValueError("Unable to resolve SolitonCoreConfig from vllm_config")
                cfg = SolitonCoreConfig.from_pretrained(model_path)
        else:
            raise ValueError("Either vllm_config or soliton_config must be provided")

        self.config = cfg
        self.prefix = prefix
        self.core = SolitonCoreForCausalLM(cfg)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """vLLM-contract token embedding lookup."""
        return self.core.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """vLLM-contract forward returning post-norm hidden states."""
        return self.core.model(
            input_ids=input_ids,
            position_ids=positions,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """vLLM-contract logit projection."""
        return self.core.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """vLLM-contract streaming weight loader."""
        params_dict = dict(self.core.named_parameters())
        buffers_dict = dict(self.core.named_buffers())
        loaded: set[str] = set()
        for name, weight in weights:
            clean = name
            if clean.startswith("core."):
                clean = clean[len("core.") :]
            if clean in params_dict:
                p = params_dict[clean]
                with torch.no_grad():
                    p.copy_(weight.to(device=p.device, dtype=p.dtype))
                loaded.add(name)
            elif clean in buffers_dict:
                b = buffers_dict[clean]
                with torch.no_grad():
                    b.copy_(weight.to(device=b.device, dtype=b.dtype))
                loaded.add(name)
        return loaded


def register_soliton_core_in_vllm() -> tuple[bool, str]:
    """Register ``SolitonCoreForCausalLM`` into vLLM's ``ModelRegistry`` out-of-tree."""
    try:
        from vllm.model_executor.models.registry import ModelRegistry

        ModelRegistry.register_model(
            "SolitonCoreForCausalLM",
            VllmSolitonCoreForCausalLM,
        )
        supported = "SolitonCoreForCausalLM" in ModelRegistry.get_supported_archs()
        if not supported:
            return False, "SolitonCoreForCausalLM not visible in ModelRegistry after registration"
        return True, "SolitonCoreForCausalLM registered in vllm ModelRegistry"
    except Exception as exc:  # noqa: BLE001
        return False, f"vLLM registry registration failed: {exc}"


def verify_vllm_forward(
    ckpt_dir: str | pathlib.Path,
    input_ids: torch.Tensor,
    *,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Verify vLLM registry plugin + full forward pass on a converted Soliton-Core checkpoint."""
    reg_ok, reg_msg = register_soliton_core_in_vllm()
    path = pathlib.Path(ckpt_dir)
    cfg = SolitonCoreConfig.from_pretrained(path)

    plugin = VllmSolitonCoreForCausalLM(soliton_config=cfg)
    sd = _load_safetensors_dir(path, device="cpu")
    loaded = plugin.load_weights(sd.items())
    plugin = plugin.to(device=device, dtype=dtype).eval()

    ids = input_ids.to(device=device, dtype=torch.long)
    if ids.ndim == 1:
        seq_len = ids.shape[0]
        positions = torch.arange(seq_len, device=device, dtype=torch.long)
    else:
        seq_len = ids.shape[1]
        positions = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(ids.shape[0], -1)

    with torch.no_grad():
        hidden = plugin(ids, positions)
        logits = plugin.compute_logits(hidden)
        finite = bool(torch.isfinite(logits).all().item())
        last_logits = logits[-1] if logits.ndim == 2 else logits[0, -1]
        top1_id = int(torch.argmax(last_logits).item())
        top1_val = float(last_logits[top1_id].float().item())

        # Compute causal NLL over prompt tokens if length >= 2
        if ids.ndim == 2 and seq_len >= 2:
            shift_logits = logits[:, :-1, :].float()
            shift_labels = ids[:, 1:]
            nll = float(
                F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                ).item()
            )
        elif ids.ndim == 1 and seq_len >= 2:
            shift_logits = logits[:-1, :].float()
            shift_labels = ids[1:]
            nll = float(F.cross_entropy(shift_logits, shift_labels).item())
        else:
            nll = float("nan")

    return {
        "vllm_registry_ok": reg_ok,
        "vllm_registry_msg": reg_msg,
        "loaded_tensors": len(loaded),
        "logits_shape": list(logits.shape),
        "logits_finite": finite,
        "last_top1_token_id": top1_id,
        "last_top1_logit": top1_val,
        "prompt_nll": nll,
    }
