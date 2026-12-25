"""Multi-GPU out-of-core streaming distributed transmutation engine for 27B-671B+ models."""

from __future__ import annotations

from soliton_transmute.distributed.multi_gpu_orchestrator import (
    RESUME_STATE_FILENAME,
    LayerSpec,
    MultiGPUTransmuteOrchestrator,
    PipelineInterruptedError,
    QuantizedLinearResult,
    QuantizedMoEResult,
    ResumeLedger,
    compute_hessian_and_chol,
    gptq_quantize_rows,
)
from soliton_transmute.distributed.planner import (
    GPUDeviceSpec,
    GPUWorkPartition,
    HardwareTopology,
    ModelArchSpec,
    TransmuteExecutionPlan,
    compute_vram_weighted_ranges,
    plan_transmutation,
)
from soliton_transmute.distributed.shard_streamer import (
    ActivationRelayBuffer,
    LazyShardIndex,
    extract_layer_index,
)

__all__ = [
    "ActivationRelayBuffer",
    "GPUDeviceSpec",
    "GPUWorkPartition",
    "HardwareTopology",
    "LayerSpec",
    "LazyShardIndex",
    "ModelArchSpec",
    "MultiGPUTransmuteOrchestrator",
    "PipelineInterruptedError",
    "QuantizedLinearResult",
    "QuantizedMoEResult",
    "RESUME_STATE_FILENAME",
    "ResumeLedger",
    "TransmuteExecutionPlan",
    "compute_hessian_and_chol",
    "compute_vram_weighted_ranges",
    "extract_layer_index",
    "gptq_quantize_rows",
    "plan_transmutation",
]
