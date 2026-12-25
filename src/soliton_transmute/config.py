"""Configuration, transmutation recipes, and Qwen3.5/3.8 checkpoint auto-inspector."""

from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any

from safetensors import safe_open


@dataclass
class CheckpointInfo:
    """Auto-inspected metadata for a Qwen3.5 / Qwen3.8 hybrid checkpoint."""

    model_dir: str
    architecture: str
    model_type: str
    text_model_type: str
    key_prefix: str  # "model.language_model." or "model."
    layers_prefix: str  # "model.language_model.layers." or "model.layers."
    has_vision: bool
    has_mtp: bool
    has_lm_head: bool
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool
    rms_norm_eps: float
    max_position_embeddings: int
    hidden_act: str
    layer_types: list[str]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attn_output_gate: bool
    partial_rotary_factor: float
    rope_parameters: dict[str, Any]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    dtype: str
    bos_token_id: int | None
    eos_token_id: int | None
    shard_files: list[str] = field(default_factory=list)
    weight_map: dict[str, str] = field(default_factory=dict)

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @property
    def kv_nope_dim(self) -> int:
        return self.head_dim - self.rotary_dim

    @property
    def full_attention_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]

    @property
    def linear_attention_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    def summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["num_tensors"] = len(self.weight_map)
        d.pop("weight_map", None)
        return d


@dataclass
class TransmuteRecipe:
    """Specifies Profile A (`bridge`) or Profile B (`compact`) transmutation settings."""

    profile: str = "bridge"  # "bridge" | "compact" | "idiotsavant-soliton"

    # Solitonic GDN settings
    gdn_so2_rank: int = 16
    gdn_chunk_size: int = 64
    gdn_bbp_rank: int = 8
    gdn_gl_gamma: float = 0.08
    gdn_gl_kappa: float = 0.36
    gdn_gl_mu: float = 0.28
    gdn_gl_alpha_floor: float = 0.30
    gdn_gl_strength_init: float = 0.0  # 0.0 for exact step-0 parity; unlocked in healing
    gdn_darboux_slots: int = 24
    gdn_darboux_ema: float = 0.999
    gdn_decouple_key_heads: bool = True
    gdn_z_svd_rank: int | None = None  # None keeps exact in_proj_z; int enables ASVD
    gdn_use_hadamard_state: bool = False

    # TransMLA settings
    mla_c_kv_dim: int = 512
    mla_ridge_scale: float = 1e-4
    swa_window: int = 2048
    swa_zone1_fraction: float = 0.25  # First 25% of full_attention layers tagged SWA

    # MoEfication settings
    moe_enabled: bool = True
    moe_shared_ratio: float = 0.5
    moe_num_experts: int = 8
    moe_top_k: int = 2
    moe_router_temp: float = 0.25

    # Vocab & readout adapter
    vocab_active_ids: list[int] | None = None
    readout_adapter_rank: int | None = None

    # Profile B (compact) settings
    slicegpt_target_dim: int | None = None
    bi_target_num_layers: int | None = None
    bi_protect_first: int = 2
    bi_protect_last: int = 2

    # Calibration settings
    calib_seq_len: int = 128
    calib_batch_size: int = 2
    save_dtype: str = "bfloat16"

    @classmethod
    def profile_bridge(
        cls,
        ckpt: CheckpointInfo,
        *,
        mla_c_kv_dim: int | None = None,
        gdn_z_svd_rank: int | None = None,
        moe_enabled: bool = True,
        moe_shared_ratio: float = 0.5,
        moe_num_experts: int = 8,
        moe_top_k: int = 2,
        decouple_key_heads: bool = True,
    ) -> "TransmuteRecipe":
        """Profile A (`bridge`): preserves residual width D and depth L for minimum shock."""
        joint_dim = ckpt.num_key_value_heads * (ckpt.kv_nope_dim + ckpt.head_dim)
        if mla_c_kv_dim is None:
            # 27B: joint_dim = 4 * (192+256) = 1792 -> c_kv = 512 (~3.5x KV compression)
            # 0.8B: joint_dim = 2 * (192+256) = 896 -> c_kv = 384 (~2.33x KV compression)
            if joint_dim >= 1536:
                mla_c_kv_dim = 512
            else:
                mla_c_kv_dim = max(128, min(512, (int(joint_dim * 0.45) // 64) * 64))
        return cls(
            profile="bridge",
            gdn_decouple_key_heads=decouple_key_heads,
            gdn_z_svd_rank=gdn_z_svd_rank,
            mla_c_kv_dim=mla_c_kv_dim,
            moe_enabled=moe_enabled,
            moe_shared_ratio=moe_shared_ratio,
            moe_num_experts=moe_num_experts,
            moe_top_k=moe_top_k,
            slicegpt_target_dim=None,
            bi_target_num_layers=None,
        )

    @classmethod
    def profile_compact(
        cls,
        ckpt: CheckpointInfo,
        *,
        target_hidden_size: int | None = None,
        target_num_layers: int | None = None,
        mla_c_kv_dim: int | None = None,
        gdn_z_svd_rank: int | None = None,
        moe_shared_ratio: float = 0.35,
        moe_num_experts: int = 12,
        moe_top_k: int = 2,
    ) -> "TransmuteRecipe":
        """Profile B (`compact`): adds SliceGPT width projection D -> D' and BI depth pruning L -> L'."""
        base = cls.profile_bridge(
            ckpt,
            mla_c_kv_dim=mla_c_kv_dim,
            gdn_z_svd_rank=gdn_z_svd_rank
            if gdn_z_svd_rank is not None
            else max(128, (ckpt.linear_num_value_heads * ckpt.linear_value_head_dim) // 4),
            moe_enabled=True,
            moe_shared_ratio=moe_shared_ratio,
            moe_num_experts=moe_num_experts,
            moe_top_k=moe_top_k,
        )
        base.profile = "compact"
        base.slicegpt_target_dim = target_hidden_size or int((ckpt.hidden_size * 0.75) // 64 * 64)
        base.bi_target_num_layers = target_num_layers or max(4, int(ckpt.num_hidden_layers * 0.85))
        return base

    @classmethod
    def profile_idiotsavant_soliton(
        cls,
        ckpt: CheckpointInfo,
        *,
        mla_c_kv_dim: int | None = None,
        decouple_key_heads: bool = False,
    ) -> "TransmuteRecipe":
        """Profile `idiotsavant-soliton`: PESQ-shielded TransMLA + native-H_k Solitonic-GDN + intact dense SwiGLU.

        Designed for direct vLLM serving with ZERO MoEfication shock (``KL < 0.03``):
          - ``mla_c_kv_dim=512`` (27B, 99.77%% energy, 3.5x KV compression, ``W_kr`` untouched)
            or ``384`` (0.8B)
          - ``gdn_decouple_key_heads=False`` by default so vLLM's Mamba cache matches native ``H_k``
          - ``moe_enabled=False`` (intact dense SwiGLU MLP)
        """
        joint_dim = ckpt.num_key_value_heads * (ckpt.kv_nope_dim + ckpt.head_dim)
        if mla_c_kv_dim is None:
            if joint_dim >= 1536:
                mla_c_kv_dim = 512
            elif joint_dim >= 768:
                mla_c_kv_dim = 384
            else:
                mla_c_kv_dim = max(64, min(384, (int(joint_dim * 0.5) // 64) * 64))
        return cls(
            profile="idiotsavant-soliton",
            gdn_decouple_key_heads=decouple_key_heads,
            gdn_z_svd_rank=None,
            mla_c_kv_dim=mla_c_kv_dim,
            moe_enabled=False,
            slicegpt_target_dim=None,
            bi_target_num_layers=None,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SolitonCoreConfig:
    """Full architecture configuration saved to `config.json` of a Soliton-Core checkpoint."""

    architectures: list[str] = field(default_factory=lambda: ["SolitonCoreForCausalLM"])
    model_type: str = "soliton_core"
    profile: str = "bridge"
    source_architecture: str = "Qwen3_5ForConditionalGeneration"
    source_model_type: str = "qwen3_5"

    # Backbone dimensions
    hidden_size: int = 1024
    num_hidden_layers: int = 24
    intermediate_size: int = 3584
    vocab_size: int = 248320
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 262144
    hidden_act: str = "silu"
    dtype: str = "bfloat16"
    bos_token_id: int | None = None
    eos_token_id: int | None = 248044

    # Hybrid layer layout
    layer_types: list[str] = field(default_factory=list)

    # Full-attention / TransMLA dimensions
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    attn_output_gate: bool = True
    partial_rotary_factor: float = 0.25
    rope_parameters: dict[str, Any] = field(
        default_factory=lambda: {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        }
    )
    mla_c_kv_dim: int = 384
    swa_window: int = 2048
    swa_zone1_layers: list[int] = field(default_factory=list)

    # Solitonic GDN dimensions
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    gdn_so2_rank: int = 16
    gdn_chunk_size: int = 64
    gdn_bbp_rank: int = 8
    gdn_gl_gamma: float = 0.08
    gdn_gl_kappa: float = 0.36
    gdn_gl_mu: float = 0.28
    gdn_gl_alpha_floor: float = 0.30
    gdn_gl_strength_init: float = 0.0
    gdn_darboux_slots: int = 24
    gdn_darboux_ema: float = 0.999
    gdn_z_svd_rank: int | None = None
    gdn_use_hadamard_state: bool = False

    # Solitonic MoE dimensions
    moe_enabled: bool = True
    moe_shared_dim: int = 1792
    moe_num_experts: int = 8
    moe_expert_dim: int = 224
    moe_top_k: int = 2
    moe_router_temp: float = 0.25

    # Optional vocab / readout adapter / Profile B metadata / quantization_config
    readout_adapter_rank: int | None = None
    original_hidden_size: int | None = None
    kept_layer_indices: list[int] | None = None
    quantization_config: dict[str, Any] | None = None

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @property
    def kv_nope_dim(self) -> int:
        return self.head_dim - self.rotary_dim

    @classmethod
    def from_checkpoint_and_recipe(
        cls,
        ckpt: CheckpointInfo,
        recipe: TransmuteRecipe,
        *,
        kept_layer_indices: list[int] | None = None,
    ) -> "SolitonCoreConfig":
        """Construct a SolitonCoreConfig from an inspected Qwen checkpoint and recipe."""
        if kept_layer_indices is None:
            kept_layer_indices = list(range(ckpt.num_hidden_layers))
        layer_types = [ckpt.layer_types[i] for i in kept_layer_indices]
        full_attn_new_indices = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
        n_zone1 = max(1, int(round(len(full_attn_new_indices) * recipe.swa_zone1_fraction))) if full_attn_new_indices else 0
        swa_zone1_layers = full_attn_new_indices[:n_zone1]

        effective_num_k_heads = (
            ckpt.linear_num_value_heads
            if recipe.gdn_decouple_key_heads
            else ckpt.linear_num_key_heads
        )
        effective_hidden = (
            recipe.slicegpt_target_dim
            if (recipe.profile == "compact" and recipe.slicegpt_target_dim is not None)
            else ckpt.hidden_size
        )

        # Compute exact MoE dimensions so zero neurons are dropped: d_shared + E * d_exp == intermediate_size
        if recipe.moe_enabled:
            target_shared = int(round(ckpt.intermediate_size * recipe.moe_shared_ratio))
            rem = max(0, ckpt.intermediate_size - target_shared)
            d_exp = rem // recipe.moe_num_experts
            d_shared = ckpt.intermediate_size - d_exp * recipe.moe_num_experts
        else:
            d_shared = ckpt.intermediate_size
            d_exp = 0

        vocab_size = (
            len(recipe.vocab_active_ids)
            if recipe.vocab_active_ids is not None
            else ckpt.vocab_size
        )

        return cls(
            architectures=["SolitonCoreForCausalLM"],
            model_type="soliton_core",
            profile=recipe.profile,
            source_architecture=ckpt.architecture,
            source_model_type=ckpt.model_type,
            hidden_size=effective_hidden,
            num_hidden_layers=len(layer_types),
            intermediate_size=ckpt.intermediate_size,
            vocab_size=vocab_size,
            tie_word_embeddings=ckpt.tie_word_embeddings if recipe.readout_adapter_rank is None else True,
            rms_norm_eps=ckpt.rms_norm_eps,
            max_position_embeddings=ckpt.max_position_embeddings,
            hidden_act=ckpt.hidden_act,
            dtype=recipe.save_dtype,
            bos_token_id=ckpt.bos_token_id,
            eos_token_id=ckpt.eos_token_id,
            layer_types=layer_types,
            num_attention_heads=ckpt.num_attention_heads,
            num_key_value_heads=ckpt.num_key_value_heads,
            head_dim=ckpt.head_dim,
            attn_output_gate=ckpt.attn_output_gate,
            partial_rotary_factor=ckpt.partial_rotary_factor,
            rope_parameters=dict(ckpt.rope_parameters),
            mla_c_kv_dim=recipe.mla_c_kv_dim,
            swa_window=recipe.swa_window,
            swa_zone1_layers=swa_zone1_layers,
            linear_num_key_heads=effective_num_k_heads,
            linear_num_value_heads=ckpt.linear_num_value_heads,
            linear_key_head_dim=ckpt.linear_key_head_dim,
            linear_value_head_dim=ckpt.linear_value_head_dim,
            linear_conv_kernel_dim=ckpt.linear_conv_kernel_dim,
            gdn_so2_rank=recipe.gdn_so2_rank,
            gdn_chunk_size=recipe.gdn_chunk_size,
            gdn_bbp_rank=recipe.gdn_bbp_rank,
            gdn_gl_gamma=recipe.gdn_gl_gamma,
            gdn_gl_kappa=recipe.gdn_gl_kappa,
            gdn_gl_mu=recipe.gdn_gl_mu,
            gdn_gl_alpha_floor=recipe.gdn_gl_alpha_floor,
            gdn_gl_strength_init=recipe.gdn_gl_strength_init,
            gdn_darboux_slots=recipe.gdn_darboux_slots,
            gdn_darboux_ema=recipe.gdn_darboux_ema,
            gdn_z_svd_rank=recipe.gdn_z_svd_rank,
            gdn_use_hadamard_state=recipe.gdn_use_hadamard_state,
            moe_enabled=recipe.moe_enabled,
            moe_shared_dim=d_shared,
            moe_num_experts=recipe.moe_num_experts,
            moe_expert_dim=d_exp,
            moe_top_k=recipe.moe_top_k,
            moe_router_temp=recipe.moe_router_temp,
            readout_adapter_rank=recipe.readout_adapter_rank,
            original_hidden_size=ckpt.hidden_size if effective_hidden != ckpt.hidden_size else None,
            kept_layer_indices=kept_layer_indices if len(kept_layer_indices) != ckpt.num_hidden_layers else None,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d.get("quantization_config") is None:
            d.pop("quantization_config", None)
        return d

    def save_pretrained(self, dst_dir: str | pathlib.Path) -> pathlib.Path:
        dst = pathlib.Path(dst_dir)
        dst.mkdir(parents=True, exist_ok=True)
        cfg_path = dst / "config.json"
        cfg_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return cfg_path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SolitonCoreConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_pretrained(cls, model_dir: str | pathlib.Path) -> "SolitonCoreConfig":
        cfg_path = pathlib.Path(model_dir) / "config.json"
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def _discover_weight_map(model_dir: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    """Read `model.safetensors.index.json` or inspect safetensors headers directly."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = dict(data.get("weight_map", {}))
        shards = sorted(set(weight_map.values()))
        return shards, weight_map

    single = model_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            weight_map = {k: single.name for k in f.keys()}
        return [single.name], weight_map

    shards = sorted(p.name for p in model_dir.glob("*.safetensors"))
    weight_map = {}
    for shard in shards:
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                weight_map[k] = shard
    return shards, weight_map


def inspect_qwen_checkpoint(model_dir: str | pathlib.Path) -> CheckpointInfo:
    """Auto-inspect a Qwen3.5 / Qwen3.8 checkpoint directory without loading weights.

    Detects:
      - Key prefix (`model.language_model.layers.` vs `model.layers.`)
      - Layer types (`linear_attention` vs `full_attention`)
      - Attention & GDN head counts/dims, `partial_rotary_factor`, `rope_parameters`
      - `intermediate_size`, `vocab_size`, `tie_word_embeddings`, vision/MTP presence
    """
    path = pathlib.Path(model_dir)
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {path}")

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = raw_cfg.get("text_config", raw_cfg)

    shards, weight_map = _discover_weight_map(path)
    keys = list(weight_map.keys())

    # Detect key prefix from safetensors keys (or fallback to config architecture)
    if any(k.startswith("model.language_model.layers.") for k in keys):
        key_prefix = "model.language_model."
    elif any(k.startswith("model.layers.") for k in keys):
        key_prefix = "model."
    elif "text_config" in raw_cfg:
        key_prefix = "model.language_model."
    else:
        key_prefix = "model."

    layers_prefix = f"{key_prefix}layers."
    has_vision = any(k.startswith("model.visual.") or k.startswith("visual.") for k in keys) or (
        "vision_config" in raw_cfg
    )
    has_mtp = any(k.startswith("mtp.") for k in keys) or (
        int(text_cfg.get("mtp_num_hidden_layers", 0) or 0) > 0
    )
    has_lm_head = any(k == "lm_head.weight" or k.endswith(".lm_head.weight") for k in keys)

    num_hidden_layers = int(text_cfg["num_hidden_layers"])
    full_interval = int(text_cfg.get("full_attention_interval", 4))
    layer_types = text_cfg.get("layer_types")
    if not layer_types:
        layer_types = [
            "full_attention" if ((i + 1) % full_interval == 0) else "linear_attention"
            for i in range(num_hidden_layers)
        ]

    hidden_size = int(text_cfg["hidden_size"])
    num_attention_heads = int(text_cfg["num_attention_heads"])
    num_key_value_heads = int(text_cfg.get("num_key_value_heads", num_attention_heads))
    head_dim = int(text_cfg.get("head_dim", hidden_size // num_attention_heads))

    rope_params = dict(text_cfg.get("rope_parameters", {}))
    partial_rotary_factor = float(
        rope_params.get(
            "partial_rotary_factor",
            text_cfg.get("partial_rotary_factor", 0.25),
        )
    )
    if "partial_rotary_factor" not in rope_params:
        rope_params["partial_rotary_factor"] = partial_rotary_factor
    if "rope_theta" not in rope_params:
        rope_params["rope_theta"] = text_cfg.get("rope_theta", 10000000)
    if "rope_type" not in rope_params:
        rope_params["rope_type"] = "default"

    tie_word_embeddings = bool(
        text_cfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", not has_lm_head))
    )

    architectures = raw_cfg.get("architectures") or [text_cfg.get("model_type", "Qwen3_5TextModel")]
    return CheckpointInfo(
        model_dir=str(path),
        architecture=str(architectures[0]),
        model_type=str(raw_cfg.get("model_type", text_cfg.get("model_type", "qwen3_5"))),
        text_model_type=str(text_cfg.get("model_type", "qwen3_5_text")),
        key_prefix=key_prefix,
        layers_prefix=layers_prefix,
        has_vision=has_vision,
        has_mtp=has_mtp,
        has_lm_head=has_lm_head,
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        intermediate_size=int(text_cfg["intermediate_size"]),
        vocab_size=int(text_cfg["vocab_size"]),
        tie_word_embeddings=tie_word_embeddings,
        rms_norm_eps=float(text_cfg.get("rms_norm_eps", 1e-6)),
        max_position_embeddings=int(text_cfg.get("max_position_embeddings", 262144)),
        hidden_act=str(text_cfg.get("hidden_act", "silu")),
        layer_types=list(layer_types),
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        attn_output_gate=bool(text_cfg.get("attn_output_gate", True)),
        partial_rotary_factor=partial_rotary_factor,
        rope_parameters=rope_params,
        linear_num_key_heads=int(text_cfg.get("linear_num_key_heads", 16)),
        linear_num_value_heads=int(text_cfg.get("linear_num_value_heads", 16)),
        linear_key_head_dim=int(text_cfg.get("linear_key_head_dim", 128)),
        linear_value_head_dim=int(text_cfg.get("linear_value_head_dim", 128)),
        linear_conv_kernel_dim=int(text_cfg.get("linear_conv_kernel_dim", 4)),
        dtype=str(text_cfg.get("dtype", raw_cfg.get("torch_dtype", "bfloat16"))),
        bos_token_id=text_cfg.get("bos_token_id", raw_cfg.get("bos_token_id")),
        eos_token_id=text_cfg.get("eos_token_id", raw_cfg.get("eos_token_id")),
        shard_files=shards,
        weight_map=weight_map,
    )
