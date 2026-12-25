"""Out-of-core shard pull/evict scheduler and bounded-memory activation relay buffer.

Implements two primitives required to transmute 250B-671B+ checkpoints without disk
explosion or Host RAM OOM:

1. ``LazyShardIndex``:
   Parses a HuggingFace ``model.safetensors.index.json`` ``weight_map`` into an exact
   layer-to-shard dependency graph and per-shard reference count (``last_layer``).
   Pulls only the 1-3 shards required for layer ``l`` and immediately evicts any raw
   BF16 shard whose ``last_layer`` has completed.

2. ``ActivationRelayBuffer``:
   Stores layer-to-layer calibration activations ``X_l -> X_{l+1}`` in either pinned
   Host RAM (``mode="ram"``) or disk-backed ``numpy.memmap`` (``mode="nvme_mmap"``),
   preserving exact bit-for-bit shape and dtype roundtrip (including ``torch.bfloat16``).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import tempfile
from collections import defaultdict
from typing import Any, Callable, Iterator

import numpy as np
import torch


_LAYER_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\.)layers\.(\d+)\."),
    re.compile(r"(?:^|\.)h\.(\d+)\."),
    re.compile(r"(?:^|\.)blocks\.(\d+)\."),
    re.compile(r"(?:^|\.)decoder\.layer\.(\d+)\."),
)

_EPILOGUE_PATTERNS: tuple[str, ...] = (
    "lm_head.",
    "model.norm.",
    "model.language_model.norm.",
    "transformer.ln_f.",
)

_PREAMBLE_PATTERNS: tuple[str, ...] = (
    "embed_tokens.",
    "wte.",
    "word_embeddings.",
)


def extract_layer_index(tensor_name: str) -> int | None:
    """Extract the 0-based transformer layer index from a safetensors weight key."""
    for pat in _LAYER_REGEXES:
        m = pat.search(tensor_name)
        if m is not None:
            return int(m.group(1))
    return None


class LazyShardIndex:
    """Layer-to-shard dependency graph with refcount-driven Pull -> Transmute -> Evict.

    Usage::

        idx = LazyShardIndex.from_index_json("model.safetensors.index.json", work_dir=cache_dir)
        for layer_idx in idx.layer_indices:
            shards = idx.acquire_layer(layer_idx, pull_fn=download_shard)
            # ... load layer tensors from `shards` and transmute across N GPUs ...
            evicted = idx.release_layer(layer_idx)
    """

    def __init__(
        self,
        weight_map: dict[str, str],
        *,
        shard_sizes_bytes: dict[str, int] | None = None,
        work_dir: str | pathlib.Path | None = None,
        track_epilogue: bool = False,
        default_shard_bytes: int = 4_900_000_000,
    ) -> None:
        if not weight_map:
            raise ValueError("weight_map must not be empty")

        self.weight_map: dict[str, str] = dict(weight_map)
        self.work_dir: pathlib.Path | None = pathlib.Path(work_dir) if work_dir is not None else None
        self.default_shard_bytes: int = int(default_shard_bytes)
        self.track_epilogue: bool = bool(track_epilogue)

        self.shard_sizes_bytes: dict[str, int] = dict(shard_sizes_bytes or {})
        self.layer_to_shards: dict[int, list[str]] = {}
        self.shard_to_layers: dict[str, list[int]] = {}
        self.shard_first_layer: dict[str, int] = {}
        self.shard_last_layer: dict[str, int] = {}
        self.preamble_shards: list[str] = []
        self.epilogue_shards: list[str] = []

        self._build_dependency_graph()

        # Dynamic pull / refcount / eviction state
        self._shard_refcount: dict[str, int] = {}
        self._reset_runtime_state()

    def _build_dependency_graph(self) -> None:
        layer_sets: dict[int, set[str]] = defaultdict(set)
        shard_sets: dict[str, set[int]] = defaultdict(set)
        preamble_set: set[str] = set()
        epilogue_set: set[str] = set()

        for tensor_name, shard_name in self.weight_map.items():
            lidx = extract_layer_index(tensor_name)
            if lidx is not None:
                layer_sets[lidx].add(shard_name)
                shard_sets[shard_name].add(lidx)
            elif any(p in tensor_name for p in _EPILOGUE_PATTERNS):
                epilogue_set.add(shard_name)
            elif any(p in tensor_name for p in _PREAMBLE_PATTERNS):
                preamble_set.add(shard_name)

        self.layer_indices: list[int] = sorted(layer_sets.keys())
        self.all_shards: list[str] = sorted(set(self.weight_map.values()))

        for lidx in self.layer_indices:
            self.layer_to_shards[lidx] = sorted(layer_sets[lidx])

        for shard in self.all_shards:
            layers = sorted(shard_sets.get(shard, set()))
            self.shard_to_layers[shard] = layers
            if layers:
                self.shard_first_layer[shard] = layers[0]
                self.shard_last_layer[shard] = layers[-1]
            else:
                self.shard_first_layer[shard] = -1
                self.shard_last_layer[shard] = -1

        self.preamble_shards = sorted(preamble_set)
        self.epilogue_shards = sorted(epilogue_set)

    def _reset_runtime_state(self) -> None:
        self._shard_refcount = {}
        for shard in self.all_shards:
            rc = len(self.shard_to_layers.get(shard, []))
            if self.track_epilogue and shard in self.epilogue_shards:
                rc += 1
            self._shard_refcount[shard] = rc

        self.active_shards: set[str] = set()
        self.evicted_shards: set[str] = set()
        self.completed_layers: set[int] = set()
        self.epilogue_released: bool = False
        self.peak_active_shards: int = 0
        self.current_raw_disk_bytes: int = 0
        self.peak_raw_disk_bytes: int = 0
        self.total_pulled_bytes: int = 0
        self.total_evicted_bytes: int = 0

    @classmethod
    def from_index_json(
        cls,
        index_path: str | pathlib.Path,
        *,
        shard_sizes_bytes: dict[str, int] | None = None,
        work_dir: str | pathlib.Path | None = None,
        track_epilogue: bool = False,
        default_shard_bytes: int = 4_900_000_000,
    ) -> "LazyShardIndex":
        path = pathlib.Path(index_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Missing or empty 'weight_map' in {path}")
        return cls(
            weight_map=weight_map,
            shard_sizes_bytes=shard_sizes_bytes,
            work_dir=work_dir,
            track_epilogue=track_epilogue,
            default_shard_bytes=default_shard_bytes,
        )

    def shard_size_bytes(self, shard_name: str) -> int:
        if shard_name in self.shard_sizes_bytes:
            return int(self.shard_sizes_bytes[shard_name])
        if self.work_dir is not None:
            candidate = self.work_dir / shard_name
            if candidate.is_file():
                return int(candidate.stat().st_size)
        return self.default_shard_bytes

    def remaining_refcount(self, shard_name: str) -> int:
        return int(self._shard_refcount.get(shard_name, 0))

    def required_shards_for_layer(self, layer_idx: int) -> list[str]:
        if layer_idx not in self.layer_to_shards:
            raise KeyError(f"Layer {layer_idx} not found in LazyShardIndex")
        return list(self.layer_to_shards[layer_idx])

    def _pull_shard(
        self,
        shard_name: str,
        pull_fn: Callable[[str], int | pathlib.Path | None] | None,
    ) -> None:
        if shard_name in self.active_shards:
            return
        reported_size: int | None = None
        if pull_fn is not None:
            ret = pull_fn(shard_name)
            if isinstance(ret, int) and ret >= 0:
                reported_size = ret
            elif isinstance(ret, (str, pathlib.Path)):
                p = pathlib.Path(ret)
                if p.is_file():
                    reported_size = int(p.stat().st_size)
        if reported_size is not None:
            self.shard_sizes_bytes[shard_name] = reported_size
        size_b = self.shard_size_bytes(shard_name)

        self.active_shards.add(shard_name)
        self.evicted_shards.discard(shard_name)
        self.current_raw_disk_bytes += size_b
        self.total_pulled_bytes += size_b
        if len(self.active_shards) > self.peak_active_shards:
            self.peak_active_shards = len(self.active_shards)
        if self.current_raw_disk_bytes > self.peak_raw_disk_bytes:
            self.peak_raw_disk_bytes = self.current_raw_disk_bytes

    def _evict_shard(
        self,
        shard_name: str,
        evict_fn: Callable[[str], None] | None,
    ) -> None:
        if shard_name not in self.active_shards:
            return
        size_b = self.shard_size_bytes(shard_name)
        if evict_fn is not None:
            evict_fn(shard_name)
        elif self.work_dir is not None:
            target = self.work_dir / shard_name
            if target.is_file():
                target.unlink()

        self.active_shards.remove(shard_name)
        self.evicted_shards.add(shard_name)
        self.current_raw_disk_bytes = max(0, self.current_raw_disk_bytes - size_b)
        self.total_evicted_bytes += size_b

    def acquire_layer(
        self,
        layer_idx: int,
        pull_fn: Callable[[str], int | pathlib.Path | None] | None = None,
    ) -> list[str]:
        """Pull any missing shards required by ``layer_idx`` and return all needed shards."""
        shards = self.required_shards_for_layer(layer_idx)
        for s in shards:
            self._pull_shard(s, pull_fn=pull_fn)
        return shards

    def release_layer(
        self,
        layer_idx: int,
        evict_fn: Callable[[str], None] | None = None,
    ) -> list[str]:
        """Mark ``layer_idx`` complete and immediately evict shards whose refcount hits 0."""
        shards = self.required_shards_for_layer(layer_idx)
        if layer_idx in self.completed_layers:
            return []
        self.completed_layers.add(layer_idx)

        newly_evicted: list[str] = []
        for s in shards:
            self._shard_refcount[s] = max(0, self._shard_refcount.get(s, 0) - 1)
            if self._shard_refcount[s] == 0:
                self._evict_shard(s, evict_fn=evict_fn)
                newly_evicted.append(s)
        return newly_evicted

    def release_epilogue(
        self,
        evict_fn: Callable[[str], None] | None = None,
    ) -> list[str]:
        """Release epilogue shards (e.g. ``lm_head`` / final ``norm``) after the last layer."""
        if not self.track_epilogue or self.epilogue_released:
            return []
        self.epilogue_released = True
        newly_evicted: list[str] = []
        for s in self.epilogue_shards:
            self._shard_refcount[s] = max(0, self._shard_refcount.get(s, 0) - 1)
            if self._shard_refcount[s] == 0:
                self._evict_shard(s, evict_fn=evict_fn)
                newly_evicted.append(s)
        return newly_evicted

    def mark_layers_already_completed(self, completed: list[int] | set[int]) -> None:
        """Advance refcounts for layers already completed prior to a crash-resume."""
        for lidx in sorted(completed):
            if lidx in self.layer_to_shards and lidx not in self.completed_layers:
                self.completed_layers.add(lidx)
                for s in self.layer_to_shards[lidx]:
                    self._shard_refcount[s] = max(0, self._shard_refcount.get(s, 0) - 1)

    def stream_layers(
        self,
        *,
        start_layer: int = 0,
        pull_fn: Callable[[str], int | pathlib.Path | None] | None = None,
        evict_fn: Callable[[str], None] | None = None,
    ) -> Iterator[tuple[int, list[str]]]:
        """Iterate layers sequentially, automatically acquiring and evicting shards."""
        for lidx in self.layer_indices:
            if lidx < start_layer:
                continue
            shards = self.acquire_layer(lidx, pull_fn=pull_fn)
            try:
                yield lidx, shards
            finally:
                self.release_layer(lidx, evict_fn=evict_fn)

    def stats(self) -> dict[str, Any]:
        return {
            "num_layers": len(self.layer_indices),
            "num_shards": len(self.all_shards),
            "peak_active_shards": self.peak_active_shards,
            "current_active_shards": len(self.active_shards),
            "evicted_shards_count": len(self.evicted_shards),
            "peak_raw_disk_bytes": self.peak_raw_disk_bytes,
            "current_raw_disk_bytes": self.current_raw_disk_bytes,
            "total_pulled_bytes": self.total_pulled_bytes,
            "total_evicted_bytes": self.total_evicted_bytes,
        }


_TORCH_TO_NP_STORAGE: dict[torch.dtype, tuple[np.dtype, bool]] = {
    torch.float32: (np.dtype("<f4"), False),
    torch.float16: (np.dtype("<f2"), False),
    torch.float64: (np.dtype("<f8"), False),
    torch.int32: (np.dtype("<i4"), False),
    torch.int64: (np.dtype("<i8"), False),
    torch.int8: (np.dtype("<i1"), False),
    torch.uint8: (np.dtype("<u1"), False),
    # bfloat16 is stored bit-for-bit as raw uint16 in numpy.memmap
    torch.bfloat16: (np.dtype("<u2"), True),
}


class ActivationRelayBuffer:
    """Bounded-memory calibration activation relay (``X_l -> X_{l+1}``).

    Supports:
      - ``mode="ram"``: host CPU tensor (optionally pinned when CUDA is available).
      - ``mode="nvme_mmap"``: disk-backed ``numpy.memmap`` file in ``work_dir`` so even
        1M calibration tokens never OOM Host RAM or GPU VRAM.

    Guarantees exact bit-for-bit shape and dtype roundtrip for ``float32``, ``float16``,
    ``bfloat16``, ``float64``, ``int32``, ``int64``, ``int8``, and ``uint8``.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.float32,
        mode: str = "ram",
        work_dir: str | pathlib.Path | None = None,
        name: str = "activation_relay",
        pin_memory: bool = False,
        remove_on_close: bool = True,
    ) -> None:
        if not shape or any(int(d) <= 0 for d in shape):
            raise ValueError(f"shape must contain positive dimensions, got {shape}")
        if mode not in ("ram", "nvme_mmap"):
            raise ValueError(f"mode must be 'ram' or 'nvme_mmap', got {mode!r}")
        if dtype not in _TORCH_TO_NP_STORAGE:
            raise ValueError(f"Unsupported relay dtype: {dtype}")

        self.shape: tuple[int, ...] = tuple(int(d) for d in shape)
        self.dtype: torch.dtype = dtype
        self.mode: str = mode
        self.name: str = name
        self.remove_on_close: bool = bool(remove_on_close)
        self._closed: bool = False

        self._np_dtype, self._is_bf16_raw = _TORCH_TO_NP_STORAGE[dtype]
        self._tensor: torch.Tensor | None = None
        self._mmap: np.memmap | None = None
        self._mmap_path: pathlib.Path | None = None
        self._owns_temp_dir: tempfile.TemporaryDirectory[str] | None = None

        if self.mode == "ram":
            use_pin = bool(pin_memory and torch.cuda.is_available())
            self._tensor = torch.empty(self.shape, dtype=self.dtype, pin_memory=use_pin)
        else:
            if work_dir is None:
                self._owns_temp_dir = tempfile.TemporaryDirectory(prefix="soliton_relay_")
                base_dir = pathlib.Path(self._owns_temp_dir.name)
            else:
                base_dir = pathlib.Path(work_dir)
                base_dir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
            self._mmap_path = base_dir / f"{safe_name}.{os.getpid()}.mmap"
            self._mmap = np.memmap(
                str(self._mmap_path),
                dtype=self._np_dtype,
                mode="w+",
                shape=self.shape,
            )

    @property
    def num_samples(self) -> int:
        return self.shape[0]

    @property
    def nbytes(self) -> int:
        numel = 1
        for d in self.shape:
            numel *= d
        return int(numel * self._np_dtype.itemsize)

    @property
    def mmap_path(self) -> pathlib.Path | None:
        return self._mmap_path

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("ActivationRelayBuffer has already been closed")

    def write_batch(self, start_idx: int, tensor: torch.Tensor) -> None:
        """Write a contiguous slice ``[start_idx : start_idx + B, ...]`` into the relay."""
        self._check_open()
        if tensor.ndim != len(self.shape):
            raise ValueError(
                f"Rank mismatch: expected {len(self.shape)}D tensor matching {self.shape}, "
                f"got {tuple(tensor.shape)}"
            )
        if tuple(tensor.shape[1:]) != self.shape[1:]:
            raise ValueError(
                f"Trailing shape mismatch: expected {self.shape[1:]}, got {tuple(tensor.shape[1:])}"
            )
        batch_len = int(tensor.shape[0])
        end_idx = int(start_idx) + batch_len
        if start_idx < 0 or end_idx > self.num_samples:
            raise IndexError(
                f"Batch slice [{start_idx}:{end_idx}] out of bounds for num_samples={self.num_samples}"
            )

        cpu_t = tensor.detach().to(device="cpu", dtype=self.dtype).contiguous()
        if self.mode == "ram":
            assert self._tensor is not None
            self._tensor[start_idx:end_idx].copy_(cpu_t)
        else:
            assert self._mmap is not None
            if self._is_bf16_raw:
                arr = cpu_t.view(torch.uint16).numpy()
            else:
                arr = cpu_t.numpy()
            self._mmap[start_idx:end_idx] = arr

    def read_batch(
        self,
        start_idx: int,
        end_idx: int,
        *,
        device: torch.device | str | None = None,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        """Read slice ``[start_idx : end_idx, ...]`` with exact dtype and optional H2D transfer."""
        self._check_open()
        if start_idx < 0 or end_idx < start_idx or end_idx > self.num_samples:
            raise IndexError(
                f"Invalid slice [{start_idx}:{end_idx}] for num_samples={self.num_samples}"
            )

        if self.mode == "ram":
            assert self._tensor is not None
            out = self._tensor[start_idx:end_idx].clone()
        else:
            assert self._mmap is not None
            arr = np.array(self._mmap[start_idx:end_idx], copy=True)
            if self._is_bf16_raw:
                out = torch.from_numpy(arr).view(torch.bfloat16)
            else:
                out = torch.from_numpy(arr).to(dtype=self.dtype)

        if device is not None:
            out = out.to(device=device, non_blocking=non_blocking)
        return out

    def write_all(self, tensor: torch.Tensor) -> None:
        if tuple(tensor.shape) != self.shape:
            raise ValueError(f"Expected full shape {self.shape}, got {tuple(tensor.shape)}")
        self.write_batch(0, tensor)
        self.flush()

    def read_all(self, *, device: torch.device | str | None = None) -> torch.Tensor:
        return self.read_batch(0, self.num_samples, device=device)

    def iter_batches(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        non_blocking: bool = False,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        """Yield ``(start_idx, end_idx, batch_tensor)`` micro-batches across the relay."""
        self._check_open()
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        for start in range(0, self.num_samples, batch_size):
            end = min(self.num_samples, start + batch_size)
            yield start, end, self.read_batch(start, end, device=device, non_blocking=non_blocking)

    def flush(self) -> None:
        if self._mmap is not None and not self._closed:
            self._mmap.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._mmap is not None:
            try:
                self._mmap.flush()
            except Exception:  # noqa: BLE001
                pass
            del self._mmap
            self._mmap = None
        self._tensor = None
        if self.remove_on_close and self._mmap_path is not None:
            try:
                if self._mmap_path.exists():
                    self._mmap_path.unlink()
            except OSError:
                pass
        if self._owns_temp_dir is not None:
            try:
                self._owns_temp_dir.cleanup()
            except Exception:  # noqa: BLE001
                pass
            self._owns_temp_dir = None

    def __enter__(self) -> "ActivationRelayBuffer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
