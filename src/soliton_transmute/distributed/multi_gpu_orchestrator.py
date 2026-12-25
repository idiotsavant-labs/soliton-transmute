"""N-GPU Out-of-Core Streaming Transmutation Orchestrator.

Coordinates N homogeneous or heterogeneous workers (real CUDA GPUs ``[cuda:0, cuda:1, ...]``
or N concurrent CPU threads when ``CUDA_VISIBLE_DEVICES=""``) to transmute dense and MoE
transformer layers with O(1 layer) VRAM per device:

- **Row-Sharded Dense GPTQ**: computes input Hessian ``H = (2/N) X^T X`` once and partitions
  output rows proportionally to free VRAM with ZERO cross-GPU communication during Cholesky/GPTQ.
- **Expert-Parallel MoE GPTQ**: partitions ``E`` routed experts proportionally to free VRAM
  and quantizes all workers concurrently.
- **Atomic Resumable Checkpoint Ledger**: writes ``transmute_resume_state.json`` and per-layer
  shards via temp-file + ``fsync`` + ``os.replace`` for exact crash-and-resume parity.
- **Per-Worker OOM Backoff**: halves ``micro_batch_size`` cleanly on real or simulated OOM.
- **Linear ``@@TP`` Progress Reporting**: emits ``@@TP hecho=<done> total=<L> unidad=capas``.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

from soliton_transmute.distributed.planner import compute_vram_weighted_ranges
from soliton_transmute.distributed.shard_streamer import ActivationRelayBuffer, LazyShardIndex


RESUME_STATE_FILENAME = "transmute_resume_state.json"


class PipelineInterruptedError(RuntimeError):
    """Raised when a pipeline is intentionally or externally stopped after a checkpoint."""


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "cuda error: out of memory" in msg
    return False


def _atomic_write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    """Atomically persist JSON using same-directory temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp), str(path))


def _atomic_torch_save(path: pathlib.Path, obj: Any) -> None:
    """Atomically persist a PyTorch artifact via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


@dataclass
class QuantizedLinearResult:
    """Result of row-sharded Hessian-guided GPTQ quantization for a linear layer."""

    qweight: torch.Tensor  # [out_features, in_features] int8
    scales: torch.Tensor  # [out_features, num_groups] float32
    zeros: torch.Tensor | None  # [out_features, num_groups] float32 or None (symmetric)
    dequant_weight: torch.Tensor  # [out_features, in_features] float32
    bits: int
    group_size: int
    symmetric: bool
    mse: float
    worker_row_ranges: list[tuple[int, int]]
    elapsed_s: float = 0.0


@dataclass
class QuantizedMoEResult:
    """Result of expert-parallel MoE quantization across N workers."""

    experts: list[dict[str, QuantizedLinearResult]]
    worker_expert_ranges: list[tuple[int, int]]
    elapsed_s: float = 0.0


class ResumeLedger:
    """Atomic per-layer checkpoint ledger backed by ``transmute_resume_state.json``."""

    def __init__(self, checkpoint_dir: str | pathlib.Path) -> None:
        self.checkpoint_dir = pathlib.Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.checkpoint_dir / RESUME_STATE_FILENAME

    def load(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {
                "version": 1,
                "total_layers": 0,
                "completed_layers": [],
                "layer_files": {},
                "relay_file": None,
                "metadata": {},
                "updated_at": None,
            }
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def save(
        self,
        *,
        total_layers: int,
        completed_layers: Sequence[int],
        layer_files: dict[str, str],
        relay_file: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "version": 1,
            "total_layers": int(total_layers),
            "completed_layers": sorted({int(i) for i in completed_layers}),
            "layer_files": dict(layer_files),
            "relay_file": relay_file,
            "metadata": dict(metadata or {}),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        _atomic_write_json(self.state_path, payload)
        return payload


def _iter_activation_2d_batches(
    activations: torch.Tensor | ActivationRelayBuffer,
    micro_batch_size: int,
):
    """Yield 2D activation chunks ``[tokens, in_features]`` without loading full relay at once."""
    if isinstance(activations, ActivationRelayBuffer):
        for _, _, chunk in activations.iter_batches(micro_batch_size):
            yield chunk.reshape(-1, chunk.shape[-1])
        return

    if activations.ndim == 2:
        n = int(activations.shape[0])
        for start in range(0, n, micro_batch_size):
            end = min(n, start + micro_batch_size)
            yield activations[start:end]
    elif activations.ndim >= 3:
        n = int(activations.shape[0])
        for start in range(0, n, micro_batch_size):
            end = min(n, start + micro_batch_size)
            sub = activations[start:end]
            yield sub.reshape(-1, sub.shape[-1])
    else:
        raise ValueError(f"Expected activations with ndim >= 2, got shape {tuple(activations.shape)}")


@torch.no_grad()
def compute_hessian_and_chol(
    activations: torch.Tensor | ActivationRelayBuffer,
    *,
    micro_batch_size: int = 8,
    damp_percent: float = 0.01,
    device: torch.device | str = "cpu",
    batch_hook: Callable[[int, int], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact GPTQ Hessian ``H = (2/N) X^T X`` and upper Cholesky factor of ``H^{-1}``.

    Accumulates ``X^T X`` in ``float64`` so micro-batch size changes (e.g. from OOM backoff)
    produce numerically identical Hessians.
    """
    dev = torch.device(device)
    in_features = int(activations.shape[-1])
    h_acc = torch.zeros((in_features, in_features), dtype=torch.float64, device=dev)
    total_tokens = 0

    for batch_idx, chunk in enumerate(_iter_activation_2d_batches(activations, micro_batch_size)):
        if batch_hook is not None:
            batch_hook(batch_idx, micro_batch_size)
        x64 = chunk.to(device=dev, dtype=torch.float64)
        h_acc.addmm_(x64.t(), x64)
        total_tokens += int(x64.shape[0])

    if total_tokens == 0:
        raise ValueError("Cannot compute Hessian from zero activation tokens")

    h = h_acc * (2.0 / float(total_tokens))
    # Symmetrize to remove tiny floating-point asymmetry
    h = 0.5 * (h + h.t())

    diag = torch.diagonal(h)
    dead = diag <= 0.0
    if bool(dead.any()):
        h[dead, dead] = 1.0
        diag = torch.diagonal(h)

    mean_diag = float(diag.mean().item())
    base_damp = max(1e-8, float(damp_percent) * (mean_diag if mean_diag > 0.0 else 1.0))

    eye = torch.eye(in_features, dtype=torch.float64, device=dev)
    h_damped = h + base_damp * eye

    # Robust Cholesky with progressive ridge escalation if near-singular
    chol_lower: torch.Tensor | None = None
    ridge = base_damp
    for _ in range(6):
        try:
            chol_lower = torch.linalg.cholesky(h_damped)
            break
        except RuntimeError:
            ridge *= 10.0
            h_damped = h + ridge * eye

    if chol_lower is None:
        # Final fallback via eigendecomposition clamping
        eigvals, eigvecs = torch.linalg.eigh(h)
        eigvals = torch.clamp(eigvals, min=max(1e-6, base_damp))
        h_inv = (eigvecs * (1.0 / eigvals).unsqueeze(0)) @ eigvecs.t()
        h_inv = 0.5 * (h_inv + h_inv.t()) + 1e-8 * eye
        h_inv_chol = torch.linalg.cholesky(h_inv, upper=True)
    else:
        h_inv = torch.cholesky_inverse(chol_lower)
        h_inv = 0.5 * (h_inv + h_inv.t())
        try:
            h_inv_chol = torch.linalg.cholesky(h_inv, upper=True)
        except RuntimeError:
            h_inv_chol = torch.linalg.cholesky(h_inv + 1e-8 * eye, upper=True)

    return h.to(dtype=torch.float32), h_inv_chol.to(dtype=torch.float32)


@torch.no_grad()
def gptq_quantize_rows(
    weight_shard: torch.Tensor,
    h_inv_chol: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
    block_size: int = 128,
    symmetric: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Row-independent block-wise GPTQ quantization kernel.

    Every output row ``r`` is quantized strictly independently of all other rows ``r' != r``,
    guaranteeing exact mathematical equivalence between 1-GPU and N-GPU row-sharded execution.
    """
    if weight_shard.ndim != 2:
        raise ValueError(f"weight_shard must be 2D, got {tuple(weight_shard.shape)}")
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported GPTQ bitwidth {bits}; expected one of (2, 3, 4, 8)")

    rows, cols = int(weight_shard.shape[0]), int(weight_shard.shape[1])
    if int(h_inv_chol.shape[0]) != cols or int(h_inv_chol.shape[1]) != cols:
        raise ValueError(
            f"h_inv_chol shape {tuple(h_inv_chol.shape)} does not match in_features={cols}"
        )

    eff_group = cols if (group_size <= 0 or group_size > cols) else int(group_size)
    eff_block = max(1, min(int(block_size), cols))
    num_groups = (cols + eff_group - 1) // eff_group

    dev = weight_shard.device
    w_work = weight_shard.to(dtype=torch.float32).clone()
    h_inv = h_inv_chol.to(device=dev, dtype=torch.float32)

    qweight = torch.empty((rows, cols), dtype=torch.int8, device=dev)
    dequant = torch.empty((rows, cols), dtype=torch.float32, device=dev)
    scales = torch.empty((rows, num_groups), dtype=torch.float32, device=dev)
    zeros = None if symmetric else torch.empty((rows, num_groups), dtype=torch.float32, device=dev)

    if symmetric:
        qmax = float((1 << (bits - 1)) - 1)
        qmin = -qmax
    else:
        qmax = float((1 << bits) - 1)
        qmin = 0.0

    cur_scale: torch.Tensor | None = None
    cur_zero: torch.Tensor | None = None

    for i1 in range(0, cols, eff_block):
        i2 = min(i1 + eff_block, cols)
        count = i2 - i1

        w_block = w_work[:, i1:i2].clone()
        q_block_int = torch.empty((rows, count), dtype=torch.int8, device=dev)
        q_block_deq = torch.empty((rows, count), dtype=torch.float32, device=dev)
        err_block = torch.empty((rows, count), dtype=torch.float32, device=dev)
        h_block = h_inv[i1:i2, i1:i2]

        for j in range(count):
            col_idx = i1 + j
            if col_idx % eff_group == 0:
                g_idx = col_idx // eff_group
                g_end = min(col_idx + eff_group, cols)
                # Compute group scale from current unquantized slice (w_block for in-block + w_work tail)
                if g_end <= i2:
                    g_slice = w_block[:, j : j + (g_end - col_idx)]
                else:
                    g_slice = torch.cat([w_block[:, j:], w_work[:, i2:g_end]], dim=1)

                if symmetric:
                    amax = g_slice.abs().amax(dim=1)
                    cur_scale = torch.clamp(amax / max(1.0, qmax), min=1e-8)
                    scales[:, g_idx] = cur_scale
                else:
                    w_min = g_slice.amin(dim=1)
                    w_max = g_slice.amax(dim=1)
                    cur_scale = torch.clamp((w_max - w_min) / max(1.0, qmax), min=1e-8)
                    cur_zero = torch.clamp(torch.round(-w_min / cur_scale), qmin, qmax)
                    scales[:, g_idx] = cur_scale
                    assert zeros is not None
                    zeros[:, g_idx] = cur_zero

            assert cur_scale is not None
            w_col = w_block[:, j]
            d = torch.clamp(h_block[j, j], min=1e-8)

            if symmetric:
                q_int_f = torch.clamp(torch.round(w_col / cur_scale), qmin, qmax)
                q_val = q_int_f * cur_scale
                q_block_int[:, j] = q_int_f.to(torch.int8)
            else:
                assert cur_zero is not None
                q_int_f = torch.clamp(torch.round(w_col / cur_scale) + cur_zero, qmin, qmax)
                q_val = (q_int_f - cur_zero) * cur_scale
                # Store unsigned offset into int8 shifted by -128 when bits==8, else fits directly
                q_block_int[:, j] = (q_int_f - (128.0 if bits == 8 else 0.0)).to(torch.int8)

            q_block_deq[:, j] = q_val
            err = (w_col - q_val) / d
            err_block[:, j] = err
            if j + 1 < count:
                w_block[:, j + 1 :] -= err.unsqueeze(1) * h_block[j, j + 1 :].unsqueeze(0)

        qweight[:, i1:i2] = q_block_int
        dequant[:, i1:i2] = q_block_deq
        if i2 < cols:
            w_work[:, i2:] -= err_block @ h_inv[i1:i2, i2:]

    return qweight, scales, zeros, dequant


@dataclass
class LayerSpec:
    """Descriptor for one layer in ``MultiGPUTransmuteOrchestrator.run_layer_pipeline``."""

    layer_index: int
    layer_type: str  # "dense" | "moe"
    # For "dense": dict of projection_name -> weight [out, in] (e.g. {"proj": W})
    # For "moe": list of expert dicts [{"gate_proj": Wg, "up_proj": Wu, "down_proj": Wd}, ...]
    dense_weights: dict[str, torch.Tensor] | None = None
    moe_experts: list[dict[str, torch.Tensor]] | None = None
    router_weight: torch.Tensor | None = None  # optional [num_experts, hidden_size]
    top_k: int = 2
    bits: int = 4
    group_size: int = 128


class MultiGPUTransmuteOrchestrator:
    """N-worker out-of-core transmutation coordinator (CUDA multi-GPU or CPU thread workers)."""

    def __init__(
        self,
        devices: Sequence[torch.device | str] | None = None,
        *,
        num_cpu_workers: int = 1,
        vram_weights: Sequence[float] | None = None,
        micro_batch_size: int = 8,
        damp_percent: float = 0.01,
        block_size: int = 128,
        emit_tp: bool = True,
        tp_stream: Any = None,
    ) -> None:
        if devices is None:
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                self.devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
            else:
                self.devices = [torch.device("cpu")] * max(1, int(num_cpu_workers))
        else:
            if not devices:
                raise ValueError("devices sequence must not be empty")
            self.devices = [torch.device(d) for d in devices]

        self.num_workers = len(self.devices)
        if vram_weights is None:
            self.vram_weights = [1.0] * self.num_workers
        else:
            if len(vram_weights) != self.num_workers:
                raise ValueError(
                    f"len(vram_weights)={len(vram_weights)} != num_workers={self.num_workers}"
                )
            self.vram_weights = [float(w) for w in vram_weights]

        self.micro_batch_size = max(1, int(micro_batch_size))
        self.damp_percent = float(damp_percent)
        self.block_size = int(block_size)
        self.emit_tp = bool(emit_tp)
        self._tp_stream = tp_stream if tp_stream is not None else sys.stdout

        # Runtime telemetry
        self.oom_backoff_events: int = 0
        self._lock = threading.Lock()

    def _emit(self, line: str) -> None:
        if not self.emit_tp:
            return
        with self._lock:
            self._tp_stream.write(line + "\n")
            self._tp_stream.flush()

    def _run_with_oom_backoff(
        self,
        fn: Callable[[int], Any],
        *,
        initial_mb: int | None = None,
        device: torch.device | None = None,
    ) -> tuple[Any, int]:
        """Execute ``fn(micro_batch_size)`` with automatic OOM micro-batch halving."""
        mb = max(1, int(initial_mb if initial_mb is not None else self.micro_batch_size))
        while True:
            try:
                return fn(mb), mb
            except Exception as exc:  # noqa: BLE001
                if not _is_oom_error(exc):
                    raise
                if device is not None and device.type == "cuda" and torch.cuda.is_available():
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
                if mb <= 1:
                    raise
                with self._lock:
                    self.oom_backoff_events += 1
                mb = max(1, mb // 2)

    @torch.no_grad()
    def transmute_dense_layer(
        self,
        weight: torch.Tensor,
        activations: torch.Tensor | ActivationRelayBuffer,
        *,
        bits: int = 4,
        group_size: int = 128,
        symmetric: bool = True,
        h_inv_chol: torch.Tensor | None = None,
        batch_hook: Callable[[int, int], None] | None = None,
    ) -> QuantizedLinearResult:
        """VRAM-weighted Row-Sharded Dense GPTQ with zero cross-GPU communication.

        Computes the shared input Hessian ``H`` once (depends only on input activations ``X``),
        splits output rows across ``N`` workers proportionally to ``vram_weights``, runs
        independent per-worker GPTQ concurrently, and gathers the exact quantized weight.
        """
        t0 = time.perf_counter()
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])

        # Step 1: Shared input Hessian H & Cholesky H^-1 (computed once, OOM-protected)
        if h_inv_chol is None:
            hess_device = self.devices[0]
            (_, h_inv_cpu), _ = self._run_with_oom_backoff(
                lambda mb: compute_hessian_and_chol(
                    activations,
                    micro_batch_size=mb,
                    damp_percent=self.damp_percent,
                    device=hess_device,
                    batch_hook=batch_hook,
                ),
                device=hess_device,
            )
            h_inv_cpu = h_inv_cpu.to(device="cpu", dtype=torch.float32)
        else:
            h_inv_cpu = h_inv_chol.detach().to(device="cpu", dtype=torch.float32)

        # Step 2: Partition output rows proportionally to worker VRAM weights
        row_ranges = compute_vram_weighted_ranges(out_features, self.vram_weights, align=1)
        weight_cpu = weight.detach().to(device="cpu", dtype=torch.float32)

        def _worker_fn(worker_idx: int) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
            r0, r1 = row_ranges[worker_idx]
            dev = self.devices[worker_idx]
            if r0 == r1:
                empty_q = torch.empty((0, in_features), dtype=torch.int8)
                eff_g = in_features if (group_size <= 0 or group_size > in_features) else group_size
                ng = (in_features + eff_g - 1) // eff_g
                empty_s = torch.empty((0, ng), dtype=torch.float32)
                empty_z = None if symmetric else torch.empty((0, ng), dtype=torch.float32)
                empty_d = torch.empty((0, in_features), dtype=torch.float32)
                return worker_idx, empty_q, empty_s, empty_z, empty_d

            w_slice = weight_cpu[r0:r1, :]
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    stream = torch.cuda.Stream(device=dev)
                    with torch.cuda.stream(stream):
                        w_dev = w_slice.to(device=dev, non_blocking=True)
                        h_dev = h_inv_cpu.to(device=dev, non_blocking=True)
                        qw, sc, zr, dq = gptq_quantize_rows(
                            w_dev,
                            h_dev,
                            bits=bits,
                            group_size=group_size,
                            block_size=self.block_size,
                            symmetric=symmetric,
                        )
                        qw_c = qw.to("cpu", non_blocking=True)
                        sc_c = sc.to("cpu", non_blocking=True)
                        zr_c = None if zr is None else zr.to("cpu", non_blocking=True)
                        dq_c = dq.to("cpu", non_blocking=True)
                    stream.synchronize()
                    return worker_idx, qw_c, sc_c, zr_c, dq_c
            else:
                qw, sc, zr, dq = gptq_quantize_rows(
                    w_slice,
                    h_inv_cpu,
                    bits=bits,
                    group_size=group_size,
                    block_size=self.block_size,
                    symmetric=symmetric,
                )
                return worker_idx, qw, sc, zr, dq

        # Step 3: Concurrent zero-communication execution across N workers
        if self.num_workers == 1:
            results = [_worker_fn(0)]
        else:
            with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
                futs = [pool.submit(_worker_fn, i) for i in range(self.num_workers)]
                results = [f.result() for f in futs]

        results.sort(key=lambda item: item[0])
        qweight = torch.cat([r[1] for r in results], dim=0)
        scales = torch.cat([r[2] for r in results], dim=0)
        zeros = None if symmetric else torch.cat([r[3] for r in results if r[3] is not None], dim=0)
        dequant = torch.cat([r[4] for r in results], dim=0)

        mse = float(torch.mean((weight_cpu - dequant) ** 2).item())
        return QuantizedLinearResult(
            qweight=qweight,
            scales=scales,
            zeros=zeros,
            dequant_weight=dequant,
            bits=bits,
            group_size=group_size,
            symmetric=symmetric,
            mse=mse,
            worker_row_ranges=row_ranges,
            elapsed_s=time.perf_counter() - t0,
        )

    @torch.no_grad()
    def transmute_moe_layer(
        self,
        experts: Sequence[dict[str, torch.Tensor]],
        activations: torch.Tensor | ActivationRelayBuffer,
        *,
        expert_inputs: dict[int, torch.Tensor] | None = None,
        bits: int = 4,
        group_size: int = 128,
        symmetric: bool = True,
    ) -> QuantizedMoEResult:
        """VRAM-weighted Expert-Parallel MoE GPTQ across N concurrent workers.

        Each expert ``e`` is a mapping of projection names (e.g. ``gate_proj``, ``up_proj``,
        ``down_proj``) to 2D weight tensors. Experts are partitioned proportionally to
        ``vram_weights`` and quantized concurrently with zero cross-worker synchronization.
        """
        t0 = time.perf_counter()
        num_experts = len(experts)
        if num_experts == 0:
            raise ValueError("experts must be non-empty")

        # Shared input Hessian for hidden-dimension projections (gate_proj, up_proj, etc.)
        hess_device = self.devices[0]
        (_, shared_h_inv_cpu), _ = self._run_with_oom_backoff(
            lambda mb: compute_hessian_and_chol(
                activations,
                micro_batch_size=mb,
                damp_percent=self.damp_percent,
                device=hess_device,
            ),
            device=hess_device,
        )
        shared_h_inv_cpu = shared_h_inv_cpu.to(device="cpu", dtype=torch.float32)

        # Keep a 2D CPU view of shared activations only if down_proj needs SwiGLU intermediate Hessian
        shared_x_2d: torch.Tensor | None = None
        needs_intermediate = any("down_proj" in exp for exp in experts)
        if needs_intermediate:
            if isinstance(activations, ActivationRelayBuffer):
                shared_x_2d = activations.read_all().to(dtype=torch.float32).reshape(-1, activations.shape[-1])
            else:
                shared_x_2d = activations.detach().to(device="cpu", dtype=torch.float32).reshape(-1, activations.shape[-1])

        expert_ranges = compute_vram_weighted_ranges(num_experts, self.vram_weights, align=1)
        out_experts: list[dict[str, QuantizedLinearResult] | None] = [None] * num_experts

        def _quantize_expert_partition(worker_idx: int) -> list[tuple[int, dict[str, QuantizedLinearResult]]]:
            e0, e1 = expert_ranges[worker_idx]
            dev = self.devices[worker_idx]
            local_results: list[tuple[int, dict[str, QuantizedLinearResult]]] = []
            if e0 == e1:
                return local_results

            stream = torch.cuda.Stream(device=dev) if dev.type == "cuda" else None

            def _run_on_dev() -> None:
                h_shared_dev = shared_h_inv_cpu.to(device=dev, non_blocking=(dev.type == "cuda"))
                for e_idx in range(e0, e1):
                    exp_weights = experts[e_idx]
                    exp_x = (
                        expert_inputs[e_idx].to(device=dev, dtype=torch.float32)
                        if (expert_inputs is not None and e_idx in expert_inputs)
                        else None
                    )
                    if exp_x is not None:
                        _, h_in_dev = compute_hessian_and_chol(
                            exp_x,
                            micro_batch_size=self.micro_batch_size,
                            damp_percent=self.damp_percent,
                            device=dev,
                        )
                    else:
                        h_in_dev = h_shared_dev

                    q_map: dict[str, QuantizedLinearResult] = {}
                    deq_gate: torch.Tensor | None = None
                    deq_up: torch.Tensor | None = None

                    # Quantize input-dim projections first (gate_proj, up_proj, etc.)
                    for pname, pw in exp_weights.items():
                        if pname == "down_proj":
                            continue
                        t_p = time.perf_counter()
                        w_dev = pw.detach().to(device=dev, dtype=torch.float32)
                        qw, sc, zr, dq = gptq_quantize_rows(
                            w_dev,
                            h_in_dev,
                            bits=bits,
                            group_size=group_size,
                            block_size=self.block_size,
                            symmetric=symmetric,
                        )
                        if pname == "gate_proj":
                            deq_gate = dq
                        elif pname == "up_proj":
                            deq_up = dq
                        mse = float(torch.mean((w_dev - dq) ** 2).item())
                        q_map[pname] = QuantizedLinearResult(
                            qweight=qw.to("cpu"),
                            scales=sc.to("cpu"),
                            zeros=None if zr is None else zr.to("cpu"),
                            dequant_weight=dq.to("cpu"),
                            bits=bits,
                            group_size=group_size,
                            symmetric=symmetric,
                            mse=mse,
                            worker_row_ranges=[(0, int(pw.shape[0]))],
                            elapsed_s=time.perf_counter() - t_p,
                        )

                    # Quantize down_proj using intermediate SwiGLU activations if present
                    if "down_proj" in exp_weights:
                        t_p = time.perf_counter()
                        w_down = exp_weights["down_proj"].detach().to(device=dev, dtype=torch.float32)
                        x_src = exp_x if exp_x is not None else (
                            shared_x_2d.to(device=dev) if shared_x_2d is not None else None
                        )
                        if x_src is not None and deq_gate is not None and deq_up is not None:
                            inter = torch.nn.functional.silu(x_src @ deq_gate.t()) * (x_src @ deq_up.t())
                            _, h_down_dev = compute_hessian_and_chol(
                                inter,
                                micro_batch_size=self.micro_batch_size,
                                damp_percent=self.damp_percent,
                                device=dev,
                            )
                        else:
                            # Identity fallback if expert has standalone down_proj without gate/up
                            d_inter = int(w_down.shape[1])
                            h_down_dev = torch.eye(d_inter, dtype=torch.float32, device=dev)

                        qw, sc, zr, dq = gptq_quantize_rows(
                            w_down,
                            h_down_dev,
                            bits=bits,
                            group_size=group_size,
                            block_size=self.block_size,
                            symmetric=symmetric,
                        )
                        mse = float(torch.mean((w_down - dq) ** 2).item())
                        q_map["down_proj"] = QuantizedLinearResult(
                            qweight=qw.to("cpu"),
                            scales=sc.to("cpu"),
                            zeros=None if zr is None else zr.to("cpu"),
                            dequant_weight=dq.to("cpu"),
                            bits=bits,
                            group_size=group_size,
                            symmetric=symmetric,
                            mse=mse,
                            worker_row_ranges=[(0, int(w_down.shape[0]))],
                            elapsed_s=time.perf_counter() - t_p,
                        )

                    local_results.append((e_idx, q_map))

            if dev.type == "cuda":
                assert stream is not None
                with torch.cuda.device(dev):
                    with torch.cuda.stream(stream):
                        _run_on_dev()
                    stream.synchronize()
            else:
                _run_on_dev()
            return local_results

        if self.num_workers == 1:
            worker_chunks = [_quantize_expert_partition(0)]
        else:
            with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
                futs = [pool.submit(_quantize_expert_partition, i) for i in range(self.num_workers)]
                worker_chunks = [f.result() for f in futs]

        for chunk in worker_chunks:
            for e_idx, q_map in chunk:
                out_experts[e_idx] = q_map

        final_experts = [e for e in out_experts if e is not None]
        assert len(final_experts) == num_experts
        return QuantizedMoEResult(
            experts=final_experts,
            worker_expert_ranges=expert_ranges,
            elapsed_s=time.perf_counter() - t0,
        )

    @torch.no_grad()
    def _propagate_relay_dense(
        self,
        relay_in: ActivationRelayBuffer,
        relay_out: ActivationRelayBuffer,
        quant_projs: dict[str, QuantizedLinearResult],
    ) -> None:
        """Propagate activations ``X_l -> X_{l+1}`` through a quantized dense layer."""
        # Residual update using gate/up/down if SwiGLU, else direct square projection
        has_swiglu = all(k in quant_projs for k in ("gate_proj", "up_proj", "down_proj"))
        for start, _, batch in relay_in.iter_batches(self.micro_batch_size):
            x = batch.to(dtype=torch.float32)
            if has_swiglu:
                wg = quant_projs["gate_proj"].dequant_weight
                wu = quant_projs["up_proj"].dequant_weight
                wd = quant_projs["down_proj"].dequant_weight
                delta = (torch.nn.functional.silu(x @ wg.t()) * (x @ wu.t())) @ wd.t()
                y = x + 0.1 * delta
            else:
                first_w = next(iter(quant_projs.values())).dequant_weight
                if first_w.shape[0] == first_w.shape[1]:
                    y = x + 0.1 * (x @ first_w.t())
                else:
                    y = x
            relay_out.write_batch(start, y.to(dtype=relay_out.dtype))
        relay_out.flush()

    @torch.no_grad()
    def _propagate_relay_moe(
        self,
        relay_in: ActivationRelayBuffer,
        relay_out: ActivationRelayBuffer,
        moe_res: QuantizedMoEResult,
        router_weight: torch.Tensor | None,
        top_k: int,
    ) -> None:
        """Propagate activations ``X_l -> X_{l+1}`` through a quantized MoE layer."""
        num_experts = len(moe_res.experts)
        k = max(1, min(int(top_k), num_experts))
        rw = None if router_weight is None else router_weight.to(device="cpu", dtype=torch.float32)

        for start, _, batch in relay_in.iter_batches(self.micro_batch_size):
            x = batch.to(dtype=torch.float32)
            orig_shape = x.shape
            x2d = x.reshape(-1, orig_shape[-1])
            out2d = torch.zeros_like(x2d)

            if rw is not None:
                logits = x2d @ rw.t()
                top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
                gates = torch.softmax(top_vals, dim=-1)
            else:
                # Deterministic round-robin routing fallback when no router weight is given
                top_idx = torch.arange(k, dtype=torch.long).unsqueeze(0).expand(x2d.shape[0], k)
                gates = torch.full((x2d.shape[0], k), 1.0 / float(k), dtype=torch.float32)

            for e_idx in range(num_experts):
                mask = top_idx == e_idx
                if not bool(mask.any()):
                    continue
                tok_rows, slot_cols = torch.nonzero(mask, as_tuple=True)
                xe = x2d[tok_rows]
                exp_q = moe_res.experts[e_idx]
                if all(p in exp_q for p in ("gate_proj", "up_proj", "down_proj")):
                    wg = exp_q["gate_proj"].dequant_weight
                    wu = exp_q["up_proj"].dequant_weight
                    wd = exp_q["down_proj"].dequant_weight
                    ye = (torch.nn.functional.silu(xe @ wg.t()) * (xe @ wu.t())) @ wd.t()
                else:
                    first_w = next(iter(exp_q.values())).dequant_weight
                    ye = xe @ first_w.t() if first_w.shape[0] == first_w.shape[1] else xe
                w_gate = gates[tok_rows, slot_cols].unsqueeze(-1)
                out2d.index_add_(0, tok_rows, ye * w_gate)

            y = x + 0.1 * out2d.reshape(orig_shape)
            relay_out.write_batch(start, y.to(dtype=relay_out.dtype))
        relay_out.flush()

    def run_layer_pipeline(
        self,
        layers: Sequence[LayerSpec],
        initial_activations: torch.Tensor,
        *,
        checkpoint_dir: str | pathlib.Path,
        relay_mode: str = "ram",
        shard_index: LazyShardIndex | None = None,
        pull_fn: Callable[[str], int | pathlib.Path | None] | None = None,
        evict_fn: Callable[[str], None] | None = None,
        stop_after_layer: int | None = None,
    ) -> dict[str, Any]:
        """Run a full resumable multi-layer streaming transmutation pipeline.

        Persists each quantized layer artifact and ``transmute_resume_state.json`` atomically
        so a crash at any layer boundary resumes with bit-for-bit identical final outputs.
        """
        ckpt_path = pathlib.Path(checkpoint_dir)
        ckpt_path.mkdir(parents=True, exist_ok=True)
        ledger = ResumeLedger(ckpt_path)
        state = ledger.load()

        total_layers = len(layers)
        completed_set: set[int] = set(int(i) for i in state.get("completed_layers", []))
        layer_files: dict[str, str] = dict(state.get("layer_files", {}))

        if shard_index is not None and completed_set:
            shard_index.mark_layers_already_completed(completed_set)

        self._emit("@@TP pasos=transmutar_capas")
        self._emit(
            f'@@TP fase=transmutar_capas tope=3600 detalle="{self.num_workers} workers, {total_layers} capas"'
        )

        # Initialize ping-pong activation relays (restoring saved relay tensor on resume!)
        relay_in = ActivationRelayBuffer(
            shape=tuple(initial_activations.shape),
            dtype=initial_activations.dtype,
            mode=relay_mode,
            work_dir=ckpt_path / "relay_tmp",
            name="relay_a",
        )
        relay_out = ActivationRelayBuffer(
            shape=tuple(initial_activations.shape),
            dtype=initial_activations.dtype,
            mode=relay_mode,
            work_dir=ckpt_path / "relay_tmp",
            name="relay_b",
        )

        try:
            saved_relay_name = state.get("relay_file")
            if completed_set and saved_relay_name and (ckpt_path / saved_relay_name).is_file():
                restored_x = torch.load(ckpt_path / saved_relay_name, map_location="cpu", weights_only=True)
                relay_in.write_all(restored_x)
            else:
                relay_in.write_all(initial_activations)

            for spec in layers:
                lidx = int(spec.layer_index)
                if lidx in completed_set:
                    self._emit(
                        f'@@TP hecho={len(completed_set)} total={total_layers} unidad=capas '
                        f'detalle="capa {lidx} ya completada (resume)"'
                    )
                    continue

                if shard_index is not None:
                    shard_index.acquire_layer(lidx, pull_fn=pull_fn)

                artifact: dict[str, Any]
                if spec.layer_type == "dense":
                    if not spec.dense_weights:
                        raise ValueError(f"Layer {lidx} is dense but dense_weights is empty")
                    quant_map: dict[str, QuantizedLinearResult] = {}
                    # Share Hessian across projections sharing the same input dimension (e.g. gate & up)
                    h_cache: dict[int, torch.Tensor] = {}
                    for pname, w in spec.dense_weights.items():
                        d_in = int(w.shape[1])
                        if pname == "down_proj" and "gate_proj" in quant_map and "up_proj" in quant_map:
                            # Compute intermediate activations for down_proj
                            x_all = relay_in.read_all().to(dtype=torch.float32)
                            wg = quant_map["gate_proj"].dequant_weight
                            wu = quant_map["up_proj"].dequant_weight
                            inter = torch.nn.functional.silu(x_all @ wg.t()) * (x_all @ wu.t())
                            quant_map[pname] = self.transmute_dense_layer(
                                w, inter, bits=spec.bits, group_size=spec.group_size
                            )
                        else:
                            if d_in not in h_cache:
                                _, h_inv = compute_hessian_and_chol(
                                    relay_in,
                                    micro_batch_size=self.micro_batch_size,
                                    damp_percent=self.damp_percent,
                                    device=self.devices[0],
                                )
                                h_cache[d_in] = h_inv.to("cpu")
                            quant_map[pname] = self.transmute_dense_layer(
                                w,
                                relay_in,
                                bits=spec.bits,
                                group_size=spec.group_size,
                                h_inv_chol=h_cache[d_in],
                            )
                    self._propagate_relay_dense(relay_in, relay_out, quant_map)
                    artifact = {
                        "layer_index": lidx,
                        "layer_type": "dense",
                        "projections": {
                            k: {
                                "qweight": v.qweight,
                                "scales": v.scales,
                                "dequant_weight": v.dequant_weight,
                                "bits": v.bits,
                                "group_size": v.group_size,
                                "mse": v.mse,
                            }
                            for k, v in quant_map.items()
                        },
                    }
                elif spec.layer_type == "moe":
                    if not spec.moe_experts:
                        raise ValueError(f"Layer {lidx} is moe but moe_experts is empty")
                    moe_res = self.transmute_moe_layer(
                        spec.moe_experts,
                        relay_in,
                        bits=spec.bits,
                        group_size=spec.group_size,
                    )
                    self._propagate_relay_moe(
                        relay_in, relay_out, moe_res, spec.router_weight, spec.top_k
                    )
                    artifact = {
                        "layer_index": lidx,
                        "layer_type": "moe",
                        "experts": [
                            {
                                k: {
                                    "qweight": v.qweight,
                                    "scales": v.scales,
                                    "dequant_weight": v.dequant_weight,
                                    "bits": v.bits,
                                    "group_size": v.group_size,
                                    "mse": v.mse,
                                }
                                for k, v in exp_map.items()
                            }
                            for exp_map in moe_res.experts
                        ],
                    }
                else:
                    raise ValueError(f"Unsupported layer_type: {spec.layer_type!r}")

                # Swap ping-pong relays so relay_in holds X_{l+1}
                relay_in, relay_out = relay_out, relay_in

                # Atomically save quantized layer shard + updated activation relay + resume ledger
                layer_filename = f"layer_{lidx:04d}.pt"
                relay_filename = "relay_latest.pt"
                _atomic_torch_save(ckpt_path / layer_filename, artifact)
                _atomic_torch_save(ckpt_path / relay_filename, relay_in.read_all())

                completed_set.add(lidx)
                layer_files[str(lidx)] = layer_filename
                ledger.save(
                    total_layers=total_layers,
                    completed_layers=sorted(completed_set),
                    layer_files=layer_files,
                    relay_file=relay_filename,
                    metadata={"num_workers": self.num_workers, "relay_mode": relay_mode},
                )

                if shard_index is not None:
                    shard_index.release_layer(lidx, evict_fn=evict_fn)

                self._emit(
                    f'@@TP hecho={len(completed_set)} total={total_layers} unidad=capas '
                    f'detalle="capa {lidx} ({spec.layer_type}) completada"'
                )

                if stop_after_layer is not None and lidx == stop_after_layer:
                    raise PipelineInterruptedError(
                        f"Simulated crash/stop after committing layer {lidx}"
                    )

            final_activations = relay_in.read_all()
            self._emit(
                f'@@TP resultado="ok {total_layers}/{total_layers} capas transmutadas '
                f'con {self.num_workers} workers"'
            )

            loaded_layers: dict[int, dict[str, Any]] = {}
            for lidx_str, fname in layer_files.items():
                loaded_layers[int(lidx_str)] = torch.load(
                    ckpt_path / fname, map_location="cpu", weights_only=True
                )

            return {
                "completed_layers": sorted(completed_set),
                "layer_files": layer_files,
                "layers": loaded_layers,
                "final_activations": final_activations,
                "resume_state_path": str(ledger.state_path),
                "shard_stats": None if shard_index is None else shard_index.stats(),
                "oom_backoff_events": self.oom_backoff_events,
            }
        finally:
            relay_in.close()
            relay_out.close()
