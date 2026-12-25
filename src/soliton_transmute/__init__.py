"""soliton-transmute: Qwen3.5/Qwen3.8 to Soliton-Core checkpoint transmutation."""

from __future__ import annotations

from soliton_transmute.config import (
    CheckpointInfo,
    SolitonCoreConfig,
    TransmuteRecipe,
    inspect_qwen_checkpoint,
)

__all__ = [
    "CheckpointInfo",
    "SolitonCoreConfig",
    "TransmuteRecipe",
    "inspect_qwen_checkpoint",
]

__version__ = "0.1.0"
