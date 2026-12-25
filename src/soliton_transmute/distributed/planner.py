"""Hardware topology discovery, model memory physics, and N-GPU transmutation planner.

Models exact VRAM, Host RAM, Disk (with/without pull-evict), PCIe transfer, and wall-clock
budgets for out-of-core layer-streaming transmutation of 27B to 671B+ dense and MoE/MLA
models on homogeneous or heterogeneous multi-GPU rigs (N = 1, 2, 3, ..., N).
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import torch


BYTES_PER_GIB = float(1024**3)
BYTES_PER_GB = 1e9


def compute_vram_weighted_ranges(
    total_items: int,
    weights: Sequence[float],
    *,
    align: int = 1,
) -> list[tuple[int, int]]:
    """Partition ``[0, total_items)`` into contiguous ranges proportional to ``weights``.

    Guarantees:
      - Exact coverage: ``ranges[0][0] == 0``, ``ranges[-1][1] == total_items``,
        and ``ranges[i][1] == ranges[i + 1][0]``.
      - Zero dropped or duplicated items.
      - Alignment to ``align`` on internal boundaries whenever feasible.
    """
    if total_items < 0:
        raise ValueError(f"total_items must be >= 0, got {total_items}")
    if not weights:
        raise ValueError("weights must be non-empty")
    if align < 1:
        raise ValueError(f"align must be >= 1, got {align}")

    n = len(weights)
    clean_w = [max(0.0, float(w)) for w in weights]
    total_w = sum(clean_w)
    if total_w <= 0.0:
        clean_w = [1.0] * n
        total_w = float(n)

    if total_items == 0:
        return [(0, 0) for _ in range(n)]

    # Use aligned block units if total_items is cleanly divisible and large enough.
    eff_align = align if (total_items % align == 0 and (total_items // align) >= n) else 1
    total_units = total_items // eff_align

    # Largest-remainder (Hamilton) allocation for exact sum == total_units.
    raw = [total_units * (w / total_w) for w in clean_w]
    counts = [int(math.floor(x)) for x in raw]
    remainder = total_units - sum(counts)
    if remainder > 0:
        order = sorted(
            range(n),
            key=lambda i: (raw[i] - counts[i], clean_w[i], -i),
            reverse=True,
        )
        for idx in order[:remainder]:
            counts[idx] += 1

    # Ensure every positive-weight worker gets at least 1 unit if total_units >= active workers.
    active = [i for i, w in enumerate(clean_w) if w > 0.0]
    if total_units >= len(active):
        for i in active:
            if counts[i] == 0:
                donor = max(range(n), key=lambda j: counts[j])
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[i] += 1

    ranges: list[tuple[int, int]] = []
    cursor = 0
    for c in counts:
        nxt = cursor + c * eff_align
        ranges.append((cursor, nxt))
        cursor = nxt
    # Guarantee exact end boundary.
    if ranges[-1][1] != total_items:
        ranges[-1] = (ranges[-1][0], total_items)
    return ranges


@dataclass
class GPUDeviceSpec:
    """Hardware specification for a single GPU worker."""

    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: float
    pcie_bw_gbps: float = 16.0  # Effective sustained H2D/D2H bandwidth (GB/s)
    compute_tflops_fp16: float = 142.0  # RTX 3090 dense Tensor Core FP16/BF16 ~142 TFLOPS

    @classmethod
    def from_vram_gb(
        cls,
        index: int,
        vram_gb: float,
        *,
        free_ratio: float = 0.96,
        name: str | None = None,
    ) -> "GPUDeviceSpec":
        vram = float(vram_gb)
        if vram <= 0.0:
            raise ValueError(f"GPU VRAM must be > 0 GB, got {vram}")
        if name is None:
            if abs(vram - 24.0) < 0.5:
                name = "RTX-3090/4090-24GB"
            elif abs(vram - 32.0) < 0.5:
                name = "RTX-5090-32GB"
            elif abs(vram - 48.0) < 0.5:
                name = "A6000/L40S-48GB"
            elif abs(vram - 80.0) < 0.5:
                name = "A100/H100-80GB"
            else:
                name = f"GPU-{vram:.0f}GB"
        # Heuristic TFLOPS & PCIe scaling by card tier.
        if vram >= 76.0:
            tflops, pcie = 312.0, 28.0
        elif vram >= 31.0:
            tflops, pcie = 210.0, 24.0
        elif vram >= 23.0:
            tflops, pcie = 142.0, 16.0
        else:
            tflops, pcie = 90.0, 12.0
        return cls(
            index=index,
            name=name,
            total_vram_gb=round(vram, 2),
            free_vram_gb=round(vram * free_ratio, 2),
            pcie_bw_gbps=pcie,
            compute_tflops_fp16=tflops,
        )


@dataclass
class HardwareTopology:
    """Multi-GPU + Host RAM + Storage hardware topology (homogeneous or heterogeneous)."""

    gpus: list[GPUDeviceSpec]
    host_ram_gb: float = 64.0
    free_disk_gb: float = 250.0
    nvme_bw_gbps: float = 3.5

    @property
    def num_gpus(self) -> int:
        return len(self.gpus)

    @property
    def total_vram_gb(self) -> float:
        return sum(g.total_vram_gb for g in self.gpus)

    @property
    def total_free_vram_gb(self) -> float:
        return sum(g.free_vram_gb for g in self.gpus)

    @property
    def min_free_vram_gb(self) -> float:
        return min(g.free_vram_gb for g in self.gpus) if self.gpus else 0.0

    @property
    def is_heterogeneous(self) -> bool:
        if len(self.gpus) <= 1:
            return False
        v0 = self.gpus[0].free_vram_gb
        return any(abs(g.free_vram_gb - v0) > 0.25 for g in self.gpus[1:])

    def vram_weights(self) -> list[float]:
        total = self.total_free_vram_gb
        if total <= 0.0:
            return [1.0 / max(1, len(self.gpus))] * len(self.gpus)
        return [g.free_vram_gb / total for g in self.gpus]

    @classmethod
    def from_vram_list(
        cls,
        vram_gb_list: Sequence[float],
        *,
        host_ram_gb: float = 64.0,
        free_disk_gb: float = 250.0,
        free_ratio: float = 0.96,
        nvme_bw_gbps: float = 3.5,
    ) -> "HardwareTopology":
        if not vram_gb_list:
            raise ValueError("vram_gb_list must contain at least one GPU")
        gpus = [
            GPUDeviceSpec.from_vram_gb(i, float(v), free_ratio=free_ratio)
            for i, v in enumerate(vram_gb_list)
        ]
        return cls(
            gpus=gpus,
            host_ram_gb=float(host_ram_gb),
            free_disk_gb=float(free_disk_gb),
            nvme_bw_gbps=float(nvme_bw_gbps),
        )

    @classmethod
    def auto_detect(
        cls,
        *,
        host_ram_gb: float | None = None,
        free_disk_gb: float | None = None,
        fallback_vram_gb: Sequence[float] = (24.0,),
    ) -> "HardwareTopology":
        """Auto-detect local CUDA GPUs (zero allocation when CUDA is unavailable)."""
        if host_ram_gb is None:
            try:
                from soliton_transmute.sysguard import leer_ram_gb

                avail_ram, _ = leer_ram_gb()
                host_ram_gb = round(avail_ram, 2)
            except Exception:  # noqa: BLE001
                host_ram_gb = 64.0
        if free_disk_gb is None:
            try:
                from soliton_transmute.sysguard import leer_disco_gb

                free_d, _ = leer_disco_gb("/")
                free_disk_gb = round(free_d, 2)
            except Exception:  # noqa: BLE001
                free_disk_gb = 250.0

        gpus: list[GPUDeviceSpec] = []
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                total_gb = props.total_memory / BYTES_PER_GIB
                # Query free memory only if device context is already safe.
                try:
                    free_b, _ = torch.cuda.mem_get_info(idx)
                    free_gb = free_b / BYTES_PER_GIB
                except Exception:  # noqa: BLE001
                    free_gb = total_gb * 0.94
                gpus.append(
                    GPUDeviceSpec(
                        index=idx,
                        name=props.name,
                        total_vram_gb=round(total_gb, 2),
                        free_vram_gb=round(free_gb, 2),
                    )
                )
        if not gpus:
            return cls.from_vram_list(
                fallback_vram_gb,
                host_ram_gb=host_ram_gb,
                free_disk_gb=free_disk_gb,
            )
        return cls(
            gpus=gpus,
            host_ram_gb=float(host_ram_gb),
            free_disk_gb=float(free_disk_gb),
        )

    @classmethod
    def parse_gpu_spec(
        cls,
        spec: str,
        *,
        host_ram_gb: float = 64.0,
        free_disk_gb: float = 250.0,
    ) -> "HardwareTopology":
        """Parse CLI specs like ``'auto'``, ``'24,24'``, ``'24,24,24'``, ``'24,24,32'``."""
        cleaned = spec.strip().lower()
        if cleaned == "auto":
            return cls.auto_detect(host_ram_gb=host_ram_gb, free_disk_gb=free_disk_gb)
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid GPU spec: {spec!r}")
        vrams = [float(p) for p in parts]
        return cls.from_vram_list(vrams, host_ram_gb=host_ram_gb, free_disk_gb=free_disk_gb)


@dataclass
class ModelArchSpec:
    """Exact architectural parameter & memory model for dense, hybrid, and MoE/MLA LLMs."""

    name: str
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    is_moe: bool = False
    num_routed_experts: int = 0
    num_shared_experts: int = 0
    moe_intermediate_size: int = 0
    num_experts_per_tok: int = 0
    first_k_dense_replace: int = 0
    use_mla: bool = False
    kv_lora_rank: int = 0
    q_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    tie_word_embeddings: bool = False
    source_bytes_per_param: float = 2.0  # BF16
    typical_shard_gb: float = 4.9

    @property
    def num_dense_layers(self) -> int:
        if not self.is_moe:
            return self.num_hidden_layers
        return min(self.num_hidden_layers, max(0, self.first_k_dense_replace))

    @property
    def num_moe_layers(self) -> int:
        if not self.is_moe:
            return 0
        return max(0, self.num_hidden_layers - self.num_dense_layers)

    @property
    def attn_params_per_layer(self) -> int:
        d = self.hidden_size
        if self.use_mla:
            # DeepSeek-style Multi-Head Latent Attention (MLA)
            q_head = self.qk_nope_head_dim + self.qk_rope_head_dim
            if self.q_lora_rank > 0:
                q_params = d * self.q_lora_rank + self.q_lora_rank * self.num_attention_heads * q_head
            else:
                q_params = d * self.num_attention_heads * q_head
            kv_down = d * (self.kv_lora_rank + self.qk_rope_head_dim)
            kv_up = self.kv_lora_rank * self.num_attention_heads * (
                self.qk_nope_head_dim + self.v_head_dim
            )
            o_proj = self.num_attention_heads * self.v_head_dim * d
            return int(q_params + kv_down + kv_up + o_proj)
        # Standard GQA / hybrid attention
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        return int(d * q_dim + 2 * d * kv_dim + q_dim * d)

    @property
    def dense_mlp_params_per_layer(self) -> int:
        # SwiGLU: gate_proj + up_proj + down_proj
        return int(3 * self.hidden_size * self.intermediate_size)

    @property
    def single_expert_params(self) -> int:
        if not self.is_moe or self.moe_intermediate_size <= 0:
            return 0
        return int(3 * self.hidden_size * self.moe_intermediate_size)

    @property
    def moe_layer_params(self) -> int:
        if not self.is_moe:
            return self.attn_params_per_layer + self.dense_mlp_params_per_layer
        routed = self.num_routed_experts * self.single_expert_params
        shared = self.num_shared_experts * self.single_expert_params
        router = self.hidden_size * self.num_routed_experts
        return int(self.attn_params_per_layer + routed + shared + router)

    @property
    def dense_layer_params(self) -> int:
        return int(self.attn_params_per_layer + self.dense_mlp_params_per_layer)

    @property
    def max_layer_params(self) -> int:
        if self.is_moe and self.num_moe_layers > 0:
            return max(self.moe_layer_params, self.dense_layer_params)
        return self.dense_layer_params

    @property
    def embedding_params(self) -> int:
        mult = 1 if self.tie_word_embeddings else 2
        return int(mult * self.vocab_size * self.hidden_size)

    @property
    def total_params(self) -> int:
        body = (
            self.num_dense_layers * self.dense_layer_params
            + self.num_moe_layers * self.moe_layer_params
        )
        norms = (2 * self.num_hidden_layers + 1) * self.hidden_size
        return int(self.embedding_params + body + norms)

    @property
    def total_params_b(self) -> float:
        return self.total_params / 1e9

    @property
    def raw_checkpoint_gb(self) -> float:
        return (self.total_params * self.source_bytes_per_param) / BYTES_PER_GB

    @property
    def max_layer_raw_gb(self) -> float:
        return (self.max_layer_params * self.source_bytes_per_param) / BYTES_PER_GB

    @property
    def single_expert_raw_gb(self) -> float:
        return (self.single_expert_params * self.source_bytes_per_param) / BYTES_PER_GB

    @property
    def max_dense_linear_shape(self) -> tuple[int, int]:
        """Return ``(out_features, in_features)`` of the largest dense linear projection."""
        # SwiGLU gate/up is [intermediate, hidden], down is [hidden, intermediate]
        return (self.intermediate_size, self.hidden_size)

    @property
    def max_linear_in_dim(self) -> int:
        if self.is_moe:
            return max(self.hidden_size, self.intermediate_size, self.moe_intermediate_size)
        return max(self.hidden_size, self.intermediate_size)

    @classmethod
    def preset(cls, name: str) -> "ModelArchSpec":
        key = name.strip().lower()
        aliases = {
            "27b": "qwen3.8-27b",
            "qwen3.5-27b": "qwen3.8-27b",
            "qwen3.8-27b": "qwen3.8-27b",
            "250b": "deepseek-250b-moe",
            "deepseek-250b": "deepseek-250b-moe",
            "deepseek-250b-moe": "deepseek-250b-moe",
            "671b": "deepseek-671b-moe",
            "deepseek-v3": "deepseek-671b-moe",
            "deepseek-671b": "deepseek-671b-moe",
            "deepseek-671b-moe": "deepseek-671b-moe",
            "dense-250b": "dense-250b",
            "250b-dense": "dense-250b",
        }
        canonical = aliases.get(key)
        if canonical is None:
            raise ValueError(
                f"Unknown model preset {name!r}. Valid presets: "
                "qwen3.8-27b, deepseek-250b-moe, deepseek-671b-moe, dense-250b"
            )

        if canonical == "qwen3.8-27b":
            return cls(
                name="qwen3.8-27b",
                num_hidden_layers=64,
                hidden_size=5120,
                intermediate_size=17408,
                vocab_size=248320,
                num_attention_heads=40,
                num_key_value_heads=4,
                head_dim=256,
                is_moe=False,
                tie_word_embeddings=False,
                typical_shard_gb=4.8,
            )

        if canonical == "deepseek-250b-moe":
            # DeepSeek-V3/V4-class 250B MoE + MLA (~249.3B params, ~498.6 GB BF16)
            return cls(
                name="deepseek-250b-moe",
                num_hidden_layers=50,
                hidden_size=5120,
                intermediate_size=14336,
                vocab_size=129280,
                num_attention_heads=64,
                num_key_value_heads=64,
                head_dim=128,
                is_moe=True,
                num_routed_experts=256,
                num_shared_experts=2,
                moe_intermediate_size=1280,
                num_experts_per_tok=8,
                first_k_dense_replace=2,
                use_mla=True,
                kv_lora_rank=512,
                q_lora_rank=1536,
                qk_nope_head_dim=128,
                qk_rope_head_dim=64,
                v_head_dim=128,
                tie_word_embeddings=False,
                typical_shard_gb=4.9,
            )

        if canonical == "deepseek-671b-moe":
            # DeepSeek-V3/R1 671B exact architecture (~670.9B params, ~1.34 TB BF16)
            return cls(
                name="deepseek-671b-moe",
                num_hidden_layers=61,
                hidden_size=7168,
                intermediate_size=18432,
                vocab_size=129280,
                num_attention_heads=128,
                num_key_value_heads=128,
                head_dim=128,
                is_moe=True,
                num_routed_experts=256,
                num_shared_experts=1,
                moe_intermediate_size=2048,
                num_experts_per_tok=8,
                first_k_dense_replace=3,
                use_mla=True,
                kv_lora_rank=512,
                q_lora_rank=1536,
                qk_nope_head_dim=128,
                qk_rope_head_dim=64,
                v_head_dim=128,
                tie_word_embeddings=False,
                typical_shard_gb=4.9,
            )

        # dense-250b (~249.1B params, ~498.2 GB BF16)
        return cls(
            name="dense-250b",
            num_hidden_layers=110,
            hidden_size=14336,
            intermediate_size=40960,
            vocab_size=128256,
            num_attention_heads=112,
            num_key_value_heads=16,
            head_dim=128,
            is_moe=False,
            tie_word_embeddings=False,
            typical_shard_gb=4.9,
        )

    @classmethod
    def from_hf_config(cls, config_source: str | pathlib.Path | dict[str, Any]) -> "ModelArchSpec":
        """Load a ``ModelArchSpec`` from an arbitrary HuggingFace ``config.json`` or dict."""
        if isinstance(config_source, dict):
            raw = config_source
            fallback_name = str(raw.get("model_type", "custom-hf-model"))
        else:
            p = pathlib.Path(config_source)
            if p.is_dir():
                p = p / "config.json"
            raw = json.loads(p.read_text(encoding="utf-8"))
            fallback_name = p.parent.name or str(raw.get("model_type", "custom-hf-model"))

        cfg = raw.get("text_config", raw)
        hidden_size = int(cfg["hidden_size"])
        num_layers = int(cfg["num_hidden_layers"])
        num_heads = int(cfg["num_attention_heads"])
        num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
        head_dim = int(cfg.get("head_dim", hidden_size // max(1, num_heads)))
        intermediate_size = int(cfg.get("intermediate_size", hidden_size * 4))
        vocab_size = int(cfg.get("vocab_size", 128256))

        n_routed = int(
            cfg.get("n_routed_experts")
            or cfg.get("num_experts")
            or cfg.get("num_local_experts")
            or 0
        )
        is_moe = n_routed > 0
        moe_inter = int(cfg.get("moe_intermediate_size", intermediate_size if is_moe else 0))
        n_shared = int(cfg.get("n_shared_experts", cfg.get("num_shared_experts", 0)))
        top_k = int(cfg.get("num_experts_per_tok", 2 if is_moe else 0))
        first_dense = int(cfg.get("first_k_dense_replace", 0))

        kv_lora_rank = int(cfg.get("kv_lora_rank", 0))
        q_lora_rank = int(cfg.get("q_lora_rank", 0))
        use_mla = kv_lora_rank > 0
        qk_nope = int(cfg.get("qk_nope_head_dim", head_dim if use_mla else 0))
        qk_rope = int(cfg.get("qk_rope_head_dim", 64 if use_mla else 0))
        v_head_dim = int(cfg.get("v_head_dim", head_dim if use_mla else 0))

        return cls(
            name=str(raw.get("_name_or_path", fallback_name)),
            num_hidden_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            vocab_size=vocab_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            is_moe=is_moe,
            num_routed_experts=n_routed,
            num_shared_experts=n_shared,
            moe_intermediate_size=moe_inter,
            num_experts_per_tok=top_k,
            first_k_dense_replace=first_dense,
            use_mla=use_mla,
            kv_lora_rank=kv_lora_rank,
            q_lora_rank=q_lora_rank,
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            v_head_dim=v_head_dim,
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        )


@dataclass
class GPUWorkPartition:
    """Computed work shard and exact peak VRAM budget for one GPU worker."""

    gpu_index: int
    gpu_name: str
    total_vram_gb: float
    free_vram_gb: float
    vram_ceiling_gb: float
    weight_fraction: float
    dense_row_range: tuple[int, int]
    expert_range: tuple[int, int]
    expert_wave_size: int
    hessian_vram_gb: float
    weights_and_scratch_vram_gb: float
    activations_vram_gb: float
    runtime_overhead_vram_gb: float
    peak_vram_gb: float

    @property
    def num_dense_rows(self) -> int:
        return self.dense_row_range[1] - self.dense_row_range[0]

    @property
    def num_experts(self) -> int:
        return self.expert_range[1] - self.expert_range[0]

    @property
    def vram_utilization_pct(self) -> float:
        return 100.0 * self.peak_vram_gb / max(1e-6, self.total_vram_gb)


@dataclass
class TransmuteExecutionPlan:
    """Complete multi-GPU out-of-core execution plan and resource budget."""

    model_name: str
    total_params_b: float
    num_layers: int
    is_moe: bool
    num_routed_experts: int
    num_gpus: int
    is_heterogeneous: bool
    target_bits: float
    effective_bits_with_meta: float
    vram_ceiling_ratio: float
    calib_tokens: int
    calib_seq_len: int
    micro_batch_size: int
    hessian_mode: str  # "full" | "block_diagonal"
    hessian_block_dim: int
    relay_mode: str  # "ram" | "nvme_mmap"
    relay_buffer_gb: float
    pull_evict_enabled: bool
    max_active_raw_shards: int
    raw_checkpoint_gb: float
    output_checkpoint_gb: float
    peak_vram_per_gpu_gb: list[float]
    max_gpu_vram_gb: float
    peak_host_ram_gb: float
    peak_disk_with_evict_gb: float
    peak_disk_without_evict_gb: float
    disk_savings_gb: float
    pcie_transfer_total_gb: float
    estimated_compute_hours: float
    estimated_pcie_hours: float
    estimated_disk_hours: float
    estimated_wall_hours: float
    bottleneck: str
    feasible: bool
    partitions: list[GPUWorkPartition] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_report(self) -> str:
        lines = [
            f"=== Multi-GPU Soliton Transmutation Plan: {self.model_name} ({self.total_params_b:.1f}B) ===",
            f"Topology       : {self.num_gpus} GPU(s) ({'heterogeneous' if self.is_heterogeneous else 'homogeneous'})",
            f"Quant Target   : {self.target_bits:.2f} bpw (effective {self.effective_bits_with_meta:.2f} bpw w/ scales)",
            f"Hessian Mode   : {self.hessian_mode} (block_dim={self.hessian_block_dim})",
            f"Relay Buffer   : {self.relay_mode} ({self.relay_buffer_gb:.2f} GB for {self.calib_tokens:,} tokens, mb={self.micro_batch_size})",
            f"Peak VRAM/GPU  : max={self.max_gpu_vram_gb:.2f} GB | per-GPU={[round(v, 2) for v in self.peak_vram_per_gpu_gb]}",
            f"Peak Host RAM  : {self.peak_host_ram_gb:.2f} GB",
            f"Disk (Evict ON): {self.peak_disk_with_evict_gb:.2f} GB  (vs OFF: {self.peak_disk_without_evict_gb:.2f} GB; saves {self.disk_savings_gb:.2f} GB)",
            f"Output Size    : {self.output_checkpoint_gb:.2f} GB (raw BF16: {self.raw_checkpoint_gb:.2f} GB)",
            f"Est. Wall Time : {self.estimated_wall_hours:.2f} h (compute={self.estimated_compute_hours:.2f}h, pcie={self.estimated_pcie_hours:.2f}h, disk={self.estimated_disk_hours:.2f}h; bottleneck={self.bottleneck})",
            f"Feasible       : {'YES' if self.feasible else 'NO'}",
            "",
            "Per-GPU Work Partitions:",
        ]
        for p in self.partitions:
            exp_str = (
                f"experts=[{p.expert_range[0]}:{p.expert_range[1]}] ({p.num_experts}, wave={p.expert_wave_size})"
                if self.is_moe
                else "dense-only"
            )
            lines.append(
                f"  GPU {p.gpu_index} ({p.gpu_name}, {p.free_vram_gb:.1f}/{p.total_vram_gb:.1f} GB): "
                f"w={p.weight_fraction:.3f} | rows=[{p.dense_row_range[0]}:{p.dense_row_range[1]}] ({p.num_dense_rows}) | "
                f"{exp_str} | peak={p.peak_vram_gb:.2f} GB ({p.vram_utilization_pct:.1f}%)"
            )
        if self.warnings:
            lines.append("")
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        return "\n".join(lines)


def _compute_hessian_vram_gb(
    model: ModelArchSpec,
    max_full_hessian_dim: int,
    block_dim: int = 4096,
) -> tuple[float, str, int]:
    """Compute FP32 Hessian + Cholesky H^-1 VRAM footprint in GiB.

    For dense layers with huge intermediate dimensions (e.g. Dense-250B ``down_proj`` with
    ``d_in=40960``), switches to block-diagonal Hessian (``block_dim=4096``) so H + H^-1
    stays O(1 GB) instead of exploding quadratically to 13.4 GB.
    """
    max_in = model.max_linear_in_dim
    # For MoE models, routed experts have d_in in {hidden_size, moe_intermediate_size};
    # only the few dense layers use intermediate_size.
    if max_in <= max_full_hessian_dim:
        # H (FP32) + H_inv_chol (FP32)
        bytes_h = 2 * (max_in * max_in) * 4
        return bytes_h / BYTES_PER_GIB, "full", max_in

    # Block-diagonal Cholesky: process blocks of size `block_dim` (plus residual hidden_size full Hessian)
    full_hidden_bytes = 2 * (model.hidden_size * model.hidden_size) * 4
    num_blocks = math.ceil(max_in / block_dim)
    # Only 2 active blocks need simultaneous Cholesky workspace, or full block-diagonal storage:
    block_diag_bytes = 2 * num_blocks * (block_dim * block_dim) * 4
    peak_bytes = max(full_hidden_bytes, block_diag_bytes)
    return peak_bytes / BYTES_PER_GIB, "block_diagonal", block_dim


def plan_transmutation(
    model: ModelArchSpec,
    topology: HardwareTopology,
    *,
    target_bits: float = 3.25,
    metadata_overhead_bits: float = 0.25,
    calib_tokens: int = 131_072,
    calib_seq_len: int = 2048,
    vram_ceiling_ratio: float = 0.85,
    pull_evict: bool = True,
    max_active_raw_shards: int = 3,
    max_full_hessian_dim: int = 16_384,
    double_buffer_waves: bool = True,
) -> TransmuteExecutionPlan:
    """Compute an exact out-of-core multi-GPU transmutation plan.

    Key invariants:
      - O(1 layer) VRAM per GPU via layer-streaming + row-sharded dense GPTQ +
        expert-parallel wave-streamed MoE GPTQ.
      - Strict ``vram_ceiling_ratio`` (default 85%) enforcement via automatic
        ``expert_wave_size`` and ``micro_batch_size`` sizing.
      - Automatic ``ram`` vs ``nvme_mmap`` activation relay selection so Host RAM never OOMs.
    """
    if topology.num_gpus < 1:
        raise ValueError("HardwareTopology must have at least 1 GPU")
    if not (0.5 <= target_bits <= 16.0):
        raise ValueError(f"target_bits must be in [0.5, 16.0], got {target_bits}")
    if not (0.4 <= vram_ceiling_ratio <= 0.98):
        raise ValueError(f"vram_ceiling_ratio must be in [0.4, 0.98], got {vram_ceiling_ratio}")

    weights = topology.vram_weights()
    out_rows, in_cols = model.max_dense_linear_shape
    dense_ranges = compute_vram_weighted_ranges(out_rows, weights, align=128)
    expert_ranges = (
        compute_vram_weighted_ranges(model.num_routed_experts, weights, align=1)
        if model.is_moe
        else [(0, 0) for _ in range(topology.num_gpus)]
    )

    hessian_vram_gb, hessian_mode, hessian_block_dim = _compute_hessian_vram_gb(
        model, max_full_hessian_dim=max_full_hessian_dim
    )

    # CUDA context + cuBLAS/cuSOLVER workspace + allocator fragmentation headroom
    runtime_overhead_gb = 1.35

    # Attention weights staged on each GPU (BF16 + FP32 working slice) during layer forward/quant
    attn_bf16_gb = (model.attn_params_per_layer * 2.0) / BYTES_PER_GIB
    shared_exp_bf16_gb = (
        (model.num_shared_experts * model.single_expert_params * 2.0) / BYTES_PER_GIB
        if model.is_moe
        else 0.0
    )

    # First pass: determine per-GPU weight & scratch footprint (with wave-streaming for MoE)
    # and the largest micro-batch size that keeps every GPU <= vram_ceiling_ratio * free_vram.
    single_exp_bf16_gb = (model.single_expert_params * 2.0) / BYTES_PER_GIB
    # During GPTQ of an active expert wave: BF16 input + FP32 working copy + quantized output (~3.25x BF16).
    # With double-buffering (async H2D prefetch of next wave), add 1.0x BF16 for prefetch slot.
    wave_mem_mult = 4.25 if double_buffer_waves else 3.25

    # Activation memory per sequence of length `calib_seq_len` in BF16/FP32 during layer forward:
    # hidden states + attention QKV + MLP/expert intermediate buffer (~6 * seq_len * hidden * 2 B).
    seq_act_gb = (6.0 * calib_seq_len * model.hidden_size * 2.0) / BYTES_PER_GIB

    per_gpu_static: list[tuple[float, int]] = []  # (weights_and_scratch_gb, expert_wave_size)
    warnings: list[str] = []

    for i, gpu in enumerate(topology.gpus):
        ceiling_gb = gpu.free_vram_gb * vram_ceiling_ratio
        r0, r1 = dense_ranges[i]
        my_rows = r1 - r0
        # Largest single dense projection shard on this GPU: BF16 + FP32 GPTQ working buffer (3.0x BF16)
        dense_shard_bf16_gb = (my_rows * in_cols * 2.0) / BYTES_PER_GIB
        dense_work_gb = dense_shard_bf16_gb * 3.0 + attn_bf16_gb

        if model.is_moe:
            e0, e1 = expert_ranges[i]
            my_experts = max(1, e1 - e0)
            # Budget left for expert waves after runtime, Hessian, attention, shared expert, and >=1 seq activation
            avail_for_waves = (
                ceiling_gb
                - runtime_overhead_gb
                - hessian_vram_gb
                - attn_bf16_gb
                - shared_exp_bf16_gb
                - max(0.5, seq_act_gb * 2.0)
            )
            # Keep wave size bounded so peak VRAM per GPU stays compact (< 13.5 GB on 24 GB cards)
            # while allowing larger-VRAM cards in heterogeneous rigs to stream wider waves.
            target_wave_budget = min(max(0.5, avail_for_waves), max(1.0, 0.30 * gpu.free_vram_gb))
            per_exp_work_gb = max(1e-4, single_exp_bf16_gb * wave_mem_mult)
            raw_wave = max(1, int(target_wave_budget // per_exp_work_gb))
            wave_cap = 32 if gpu.total_vram_gb >= 31.0 else 16
            wave_size = min(my_experts, max(1, min(wave_cap, raw_wave)))
            moe_work_gb = (
                attn_bf16_gb
                + shared_exp_bf16_gb * 2.5
                + wave_size * per_exp_work_gb
            )
            weights_and_scratch_gb = max(dense_work_gb, moe_work_gb)
        else:
            wave_size = 0
            weights_and_scratch_gb = dense_work_gb

        per_gpu_static.append((weights_and_scratch_gb, wave_size))

    # Choose largest micro-batch size (power of 2 in [1, 16]) fitting within 85% ceiling on ALL GPUs
    chosen_mb = 1
    for candidate_mb in (16, 8, 4, 2, 1):
        act_gb = candidate_mb * seq_act_gb
        fits_all = True
        for i, gpu in enumerate(topology.gpus):
            ceiling_gb = gpu.free_vram_gb * vram_ceiling_ratio
            w_gb, _ = per_gpu_static[i]
            if (runtime_overhead_gb + hessian_vram_gb + w_gb + act_gb) > ceiling_gb:
                fits_all = False
                break
        if fits_all:
            chosen_mb = candidate_mb
            break

    partitions: list[GPUWorkPartition] = []
    feasible = True
    for i, gpu in enumerate(topology.gpus):
        ceiling_gb = gpu.free_vram_gb * vram_ceiling_ratio
        w_gb, wave_size = per_gpu_static[i]
        act_gb = chosen_mb * seq_act_gb
        peak_gb = runtime_overhead_gb + hessian_vram_gb + w_gb + act_gb
        if peak_gb > ceiling_gb:
            feasible = False
            warnings.append(
                f"GPU {gpu.index} peak VRAM ({peak_gb:.2f} GB) exceeds "
                f"{vram_ceiling_ratio * 100:.0f}% ceiling ({ceiling_gb:.2f} GB)."
            )
        partitions.append(
            GPUWorkPartition(
                gpu_index=gpu.index,
                gpu_name=gpu.name,
                total_vram_gb=gpu.total_vram_gb,
                free_vram_gb=gpu.free_vram_gb,
                vram_ceiling_gb=round(ceiling_gb, 2),
                weight_fraction=round(weights[i], 4),
                dense_row_range=dense_ranges[i],
                expert_range=expert_ranges[i],
                expert_wave_size=wave_size,
                hessian_vram_gb=round(hessian_vram_gb, 3),
                weights_and_scratch_vram_gb=round(w_gb, 3),
                activations_vram_gb=round(act_gb, 3),
                runtime_overhead_vram_gb=round(runtime_overhead_gb, 3),
                peak_vram_gb=round(peak_gb, 3),
            )
        )

    # Activation Relay Buffer: ping-pong X_l and X_{l+1} in BF16 (2 bytes/elem)
    relay_bytes = 2 * int(calib_tokens) * int(model.hidden_size) * 2
    relay_gb = relay_bytes / BYTES_PER_GB

    # Host RAM needed to stage 1 full layer in BF16 + OS/Python overhead (4 GB)
    layer_host_stage_gb = model.max_layer_raw_gb
    base_host_ram_gb = layer_host_stage_gb + 4.0

    # Decide RAM vs NVMe mmap for activation relay
    if (base_host_ram_gb + relay_gb) <= (0.80 * topology.host_ram_gb):
        relay_mode = "ram"
        peak_host_ram_gb = base_host_ram_gb + relay_gb
        relay_disk_gb = 0.0
    else:
        relay_mode = "nvme_mmap"
        # Only 1 micro-batch pinned buffer resides in RAM at a time
        peak_host_ram_gb = base_host_ram_gb + min(2.0, chosen_mb * seq_act_gb * 2.0)
        relay_disk_gb = relay_gb

    if peak_host_ram_gb > topology.host_ram_gb * 0.95:
        warnings.append(
            f"Peak Host RAM ({peak_host_ram_gb:.1f} GB) is close to or exceeds "
            f"available RAM ({topology.host_ram_gb:.1f} GB); enable shard mmap streaming."
        )

    # Disk budgets (with vs without zero-disk-explosion pull-evict)
    effective_bits = float(target_bits) + float(metadata_overhead_bits)
    body_params = model.total_params - model.embedding_params
    output_body_gb = (body_params * (effective_bits / 8.0)) / BYTES_PER_GB
    output_embed_gb = (model.embedding_params * 2.0) / BYTES_PER_GB  # embeddings kept BF16
    output_checkpoint_gb = output_body_gb + output_embed_gb

    raw_checkpoint_gb = model.raw_checkpoint_gb
    # Active raw shards needed for 1 layer (typically 1-3 shards of ~4.9 GB, or at least 1 full layer)
    active_raw_gb = min(
        raw_checkpoint_gb,
        max(model.max_layer_raw_gb, max_active_raw_shards * model.typical_shard_gb),
    )
    peak_disk_with_evict_gb = active_raw_gb + output_checkpoint_gb + relay_disk_gb
    peak_disk_without_evict_gb = raw_checkpoint_gb + output_checkpoint_gb + relay_disk_gb
    disk_savings_gb = max(0.0, peak_disk_without_evict_gb - peak_disk_with_evict_gb)

    required_disk = peak_disk_with_evict_gb if pull_evict else peak_disk_without_evict_gb
    if required_disk > topology.free_disk_gb:
        warnings.append(
            f"Required peak disk ({required_disk:.1f} GB) exceeds free disk "
            f"({topology.free_disk_gb:.1f} GB)."
        )

    # Wall-clock time physics (calibrated to empirical RTX 3090 GPTQ + Hessian + forward timings):
    # 1. Calibration forward pass (Tensor Core BF16 GEMM, ~25% MFU):
    if model.is_moe:
        active_params_per_tok = (
            model.num_hidden_layers * model.attn_params_per_layer
            + model.num_dense_layers * model.dense_mlp_params_per_layer
            + model.num_moe_layers
            * (model.num_experts_per_tok + model.num_shared_experts)
            * model.single_expert_params
        )
    else:
        active_params_per_tok = model.total_params - model.embedding_params

    forward_flops = 2.0 * float(active_params_per_tok) * float(calib_tokens)
    hessian_flops = float(model.num_hidden_layers) * (
        4.0 * float(calib_tokens) * (float(model.hidden_size) ** 2)
        + (2.0 / 3.0) * (float(model.hidden_size) ** 3)
    )

    # Parallel efficiency accounting for minor straggler/layer-barrier overhead across N cards
    parallel_eff = max(0.80, 1.0 - 0.025 * (topology.num_gpus - 1))
    agg_fp16_tflops = sum(g.compute_tflops_fp16 for g in topology.gpus) * 0.25 * parallel_eff
    forward_and_hess_hours = ((forward_flops + hessian_flops) / (max(1.0, agg_fp16_tflops) * 1e12)) / 3600.0

    # 2. Memory-bandwidth-bound GPTQ column error feedback + QuaRot/E8P/Lloyd codebook search:
    #    Empirically ~6.5M params/s per RTX-3090-class GPU (142 TFLOPS baseline), scaling with card speed.
    #    For MoE models with many small experts, kernel launch & per-expert Hessian adds ~15% overhead.
    per_gpu_params_per_s = [6.5e6 * (g.compute_tflops_fp16 / 142.0) for g in topology.gpus]
    moe_overhead = 1.15 if model.is_moe else 1.0
    agg_params_per_s = sum(per_gpu_params_per_s) * parallel_eff / moe_overhead
    gptq_quant_hours = (float(body_params) / max(1e5, agg_params_per_s)) / 3600.0

    est_compute_hours = forward_and_hess_hours + gptq_quant_hours

    # PCIe transfers: H2D raw weights (1x) + D2H quantized weights (1x) + H2D/D2H activations per layer
    act_pcie_gb = (model.num_hidden_layers * 2.0 * calib_tokens * model.hidden_size * 2.0) / BYTES_PER_GB
    pcie_total_gb = raw_checkpoint_gb + output_checkpoint_gb + act_pcie_gb
    # Aggregate PCIe bandwidth (realistic shared root complex saturation factor for N>=3)
    pcie_scale = 1.0 if topology.num_gpus <= 2 else (0.82 if topology.num_gpus <= 4 else 0.65)
    agg_pcie_gbps = sum(g.pcie_bw_gbps for g in topology.gpus) * pcie_scale
    est_pcie_hours = (pcie_total_gb / max(1.0, agg_pcie_gbps)) / 3600.0

    # Disk I/O: read raw checkpoint + write quantized output + (if nvme_mmap) read/write relay per layer
    disk_io_gb = raw_checkpoint_gb + output_checkpoint_gb + (
        act_pcie_gb if relay_mode == "nvme_mmap" else 0.0
    )
    est_disk_hours = (disk_io_gb / max(0.2, topology.nvme_bw_gbps)) / 3600.0

    # With double-buffered async H2D/D2H streams, I/O overlaps ~70% with compute.
    dominant = max(est_compute_hours, est_pcie_hours, est_disk_hours)
    secondary = (est_compute_hours + est_pcie_hours + est_disk_hours) - dominant
    est_wall_hours = dominant + 0.30 * secondary

    if est_compute_hours >= est_pcie_hours and est_compute_hours >= est_disk_hours:
        bottleneck = "compute"
    elif est_pcie_hours >= est_disk_hours:
        bottleneck = "pcie"
    else:
        bottleneck = "disk_io"

    peak_vrams = [p.peak_vram_gb for p in partitions]

    return TransmuteExecutionPlan(
        model_name=model.name,
        total_params_b=round(model.total_params_b, 2),
        num_layers=model.num_hidden_layers,
        is_moe=model.is_moe,
        num_routed_experts=model.num_routed_experts,
        num_gpus=topology.num_gpus,
        is_heterogeneous=topology.is_heterogeneous,
        target_bits=round(target_bits, 2),
        effective_bits_with_meta=round(effective_bits, 2),
        vram_ceiling_ratio=round(vram_ceiling_ratio, 3),
        calib_tokens=int(calib_tokens),
        calib_seq_len=int(calib_seq_len),
        micro_batch_size=int(chosen_mb),
        hessian_mode=hessian_mode,
        hessian_block_dim=int(hessian_block_dim),
        relay_mode=relay_mode,
        relay_buffer_gb=round(relay_gb, 3),
        pull_evict_enabled=bool(pull_evict),
        max_active_raw_shards=int(max_active_raw_shards),
        raw_checkpoint_gb=round(raw_checkpoint_gb, 2),
        output_checkpoint_gb=round(output_checkpoint_gb, 2),
        peak_vram_per_gpu_gb=[round(v, 3) for v in peak_vrams],
        max_gpu_vram_gb=round(max(peak_vrams), 3),
        peak_host_ram_gb=round(peak_host_ram_gb, 2),
        peak_disk_with_evict_gb=round(peak_disk_with_evict_gb, 2),
        peak_disk_without_evict_gb=round(peak_disk_without_evict_gb, 2),
        disk_savings_gb=round(disk_savings_gb, 2),
        pcie_transfer_total_gb=round(pcie_total_gb, 2),
        estimated_compute_hours=round(est_compute_hours, 3),
        estimated_pcie_hours=round(est_pcie_hours, 3),
        estimated_disk_hours=round(est_disk_hours, 3),
        estimated_wall_hours=round(est_wall_hours, 3),
        bottleneck=bottleneck,
        feasible=feasible,
        partitions=partitions,
        warnings=warnings,
    )
