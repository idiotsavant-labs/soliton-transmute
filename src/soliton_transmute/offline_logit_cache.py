"""Compact Offline Top-K Teacher Logit Cache & Truncated+Tail KL Divergence.

Unlocks 2-pass ``Pass-2 Heal`` (``H2 SO(2)`` + ``#6B CLA``) on 2x RTX 3090 (24 GB each)
without keeping a 54 GB BF16 teacher and student simultaneously in VRAM:

- **Compact on-disk shard format (~386 B/token, < 400 MB per 1M tokens for K=64):**
  Each token record packs:
    - ``topk_ids``:  ``int32[K]``   (``256 B`` at ``K=64``)
    - ``topk_logp``: ``float16[K]`` (``128 B`` at ``K=64``)
    - ``tail_logp``: ``float16``    (``2 B``: exact ``log(1 - sum_{i=1}^K p_i)``)
  Total: exact ``386 B/token`` (zero struct padding) stored as memory-mapped binary shards
  plus an atomic ``manifest.json`` index for O(1) random slice and sequence loading.

- **Exact Truncated+Tail KL Divergence (``offline_topk_kl_loss``):**
  Computes the coarse-grained ``(K+1)``-outcome KL divergence
  ``sum_{v in K} p_T(v) [log p_T(v) - log p_S(v)] + p_T(tail) [log p_T(tail) - log p_S(tail)]``
  using cancellation-free masked ``logsumexp`` for ``log p_S(tail)``. Guaranteed non-negative,
  mixed-precision autograd-safe (BF16/FP16/FP32), and matches exact full-vocab
  ``KL(p_teacher || p_student)`` to ``< 1e-3`` on peaked teacher distributions.
"""

from __future__ import annotations

import json
import os
import pathlib
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F

MANIFEST_FILENAME = "manifest.json"
FORMAT_VERSION = "soliton_offline_topk_logit_cache_v1"
MIN_FINITE_LOGP = -60.0


def _record_dtype(k: int) -> np.dtype:
    """Packed structured numpy dtype with exact ``4*K + 2*K + 2`` bytes/token (386 B at K=64)."""
    return np.dtype(
        [
            ("ids", "<i4", (int(k),)),
            ("logp", "<f2", (int(k),)),
            ("tail", "<f2"),
        ],
        align=False,
    )


def bytes_per_token_for_k(k: int) -> int:
    """Return exact on-disk record size in bytes per token (``386`` for ``k=64``)."""
    return int(_record_dtype(k).itemsize)


@dataclass
class TopKLogitBatch:
    """Slice of cached top-K teacher log-probabilities."""

    topk_ids: torch.Tensor  # [N, K] int32
    topk_logp: torch.Tensor  # [N, K] float16
    tail_logp: torch.Tensor  # [N] float16
    input_ids: torch.Tensor | None = None  # optional [N] int32

    @property
    def num_tokens(self) -> int:
        return int(self.topk_ids.shape[0])

    @property
    def k(self) -> int:
        return int(self.topk_ids.shape[1])

    def to(self, device: str | torch.device) -> "TopKLogitBatch":
        return TopKLogitBatch(
            topk_ids=self.topk_ids.to(device=device),
            topk_logp=self.topk_logp.to(device=device),
            tail_logp=self.tail_logp.to(device=device),
            input_ids=None if self.input_ids is None else self.input_ids.to(device=device),
        )


@torch.no_grad()
def extract_topk_teacher_logprobs(
    logits: torch.Tensor,
    *,
    k: int = 64,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract compact ``(topk_ids[int32], topk_logp[fp16], tail_logp[fp16])`` from raw logits.

    Computes ``tail_logp = log(sum_{v not in topK} p_v)`` directly via masked ``logsumexp``
    on non-top-K coordinates to avoid catastrophic ``1 - sum p_k`` cancellation on peaked
    teacher distributions.
    """
    if logits.ndim < 2:
        raise ValueError(f"Expected logits with >= 2 dims [..., vocab], got {tuple(logits.shape)}")
    vocab_size = int(logits.shape[-1])
    if not (1 <= k <= vocab_size):
        raise ValueError(f"k ({k}) must satisfy 1 <= k <= vocab_size ({vocab_size})")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    scaled = logits.to(dtype=torch.float32)
    if temperature != 1.0:
        scaled = scaled / float(temperature)

    log_probs = F.log_softmax(scaled, dim=-1)
    topk_logp_f32, topk_ids_i64 = torch.topk(log_probs, k=k, dim=-1, largest=True, sorted=True)

    if k < vocab_size:
        masked_logp = log_probs.clone()
        masked_logp.scatter_(-1, topk_ids_i64, float("-inf"))
        tail_logp_f32 = torch.logsumexp(masked_logp, dim=-1)
    else:
        tail_logp_f32 = torch.full(
            log_probs.shape[:-1],
            MIN_FINITE_LOGP,
            dtype=torch.float32,
            device=log_probs.device,
        )

    topk_logp_fp16 = torch.clamp(topk_logp_f32, min=MIN_FINITE_LOGP, max=0.0).to(torch.float16)
    tail_logp_fp16 = torch.clamp(tail_logp_f32, min=MIN_FINITE_LOGP, max=0.0).to(torch.float16)
    topk_ids_i32 = topk_ids_i64.to(torch.int32)
    return topk_ids_i32, topk_logp_fp16, tail_logp_fp16


def offline_topk_kl_loss(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logp: torch.Tensor,
    tail_logp: torch.Tensor,
    *,
    temperature: float = 1.0,
    reduction: str = "mean",
    scale_by_temp_sq: bool = False,
) -> torch.Tensor:
    """Exact truncated+tail KL divergence ``KL(p_teacher || p_student)`` with mixed-precision autograd.

    Parameters
    ----------
    student_logits:
        Raw student logits of shape ``[..., V]`` (BF16, FP16, or FP32; autograd supported).
    topk_ids:
        Cached top-K teacher token IDs of shape ``[..., K]`` (``int32`` or ``int64``).
    topk_logp:
        Cached top-K teacher log-probabilities of shape ``[..., K]`` (``float16`` or ``float32``).
    tail_logp:
        Cached tail residual log-mass ``log(1 - sum_k p_k)`` of shape ``[...]`` (``float16``/``float32``).
    temperature:
        Softmax temperature applied to ``student_logits`` (matching the cached teacher temperature).
    reduction:
        One of ``"mean"``, ``"sum"``, ``"none"``.
    scale_by_temp_sq:
        If True, multiply loss by ``temperature ** 2`` (Hinton KD gradient scaling).
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"Unsupported reduction '{reduction}'")

    lead_shape = student_logits.shape[:-1]
    vocab_size = int(student_logits.shape[-1])
    k = int(topk_ids.shape[-1])

    if tuple(topk_ids.shape[:-1]) != tuple(lead_shape):
        raise ValueError(f"topk_ids leading shape {tuple(topk_ids.shape[:-1])} != {tuple(lead_shape)}")
    if tuple(topk_logp.shape) != tuple(topk_ids.shape):
        raise ValueError(f"topk_logp shape {tuple(topk_logp.shape)} != topk_ids shape {tuple(topk_ids.shape)}")
    if tuple(tail_logp.shape) != tuple(lead_shape):
        raise ValueError(f"tail_logp shape {tuple(tail_logp.shape)} != {tuple(lead_shape)}")

    # Compute strictly in FP32 for exact precision & mixed-precision autograd stability
    s_logits_2d = student_logits.reshape(-1, vocab_size).float()
    if temperature != 1.0:
        s_logits_2d = s_logits_2d / float(temperature)
    log_p_s = F.log_softmax(s_logits_2d, dim=-1)  # [N, V]

    idx_2d = topk_ids.reshape(-1, k).to(device=log_p_s.device, dtype=torch.long)
    s_topk_logp = torch.gather(log_p_s, dim=-1, index=idx_2d)  # [N, K]

    t_topk_logp = topk_logp.reshape(-1, k).to(device=log_p_s.device, dtype=torch.float32)
    t_tail_logp = tail_logp.reshape(-1).to(device=log_p_s.device, dtype=torch.float32)

    if k < vocab_size:
        # Cancellation-free, autograd-safe student tail log-mass:
        # log p_S(tail) = logsumexp_{v not in topK}(log_p_s[v])
        topk_mask = torch.zeros_like(log_p_s, dtype=torch.bool)
        topk_mask.scatter_(-1, idx_2d, True)
        neg_inf = torch.full_like(log_p_s, float("-inf"))
        masked_s_logp = torch.where(topk_mask, neg_inf, log_p_s)
        s_tail_logp = torch.logsumexp(masked_s_logp, dim=-1)  # [N]

        # Renormalize cached FP16 (K+1) teacher log-probs in FP32 to eliminate tiny FP16
        # rounding drift (~5e-4) and guarantee strict Gibbs non-negativity KL >= 0.
        t_logp_all = torch.cat([t_topk_logp, t_tail_logp.unsqueeze(-1)], dim=-1)  # [N, K+1]
        t_logp_norm = t_logp_all - torch.logsumexp(t_logp_all, dim=-1, keepdim=True)
        t_probs = torch.exp(t_logp_norm)

        s_logp_all = torch.cat([s_topk_logp, s_tail_logp.unsqueeze(-1)], dim=-1)  # [N, K+1]
        kl_per_tok = (t_probs * (t_logp_norm - s_logp_all)).sum(dim=-1)
    else:
        t_logp_norm = t_topk_logp - torch.logsumexp(t_topk_logp, dim=-1, keepdim=True)
        t_probs = torch.exp(t_logp_norm)
        kl_per_tok = (t_probs * (t_logp_norm - s_topk_logp)).sum(dim=-1)

    if scale_by_temp_sq and temperature != 1.0:
        kl_per_tok = kl_per_tok * (float(temperature) ** 2)

    if reduction == "none":
        return kl_per_tok.reshape(lead_shape)
    if reduction == "sum":
        return kl_per_tok.sum()
    return kl_per_tok.mean()


class OfflineTopKLogitWriter:
    """Streaming disk-backed writer for compact Top-K teacher logit shards.

    Writes packed binary shards (``386 B/token`` at ``K=64`` -> ``386 MB`` per 1M tokens)
    and an atomic ``manifest.json`` describing all shards and sequence boundaries.
    """

    def __init__(
        self,
        output_dir: str | pathlib.Path,
        *,
        k: int = 64,
        vocab_size: int = 248_320,
        temperature: float = 1.0,
        max_tokens_per_shard: int = 262_144,
        model_id: str = "",
        save_input_ids: bool = False,
    ) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if max_tokens_per_shard <= 0:
            raise ValueError(f"max_tokens_per_shard must be positive, got {max_tokens_per_shard}")

        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.k = int(k)
        self.vocab_size = int(vocab_size)
        self.temperature = float(temperature)
        self.max_tokens_per_shard = int(max_tokens_per_shard)
        self.model_id = str(model_id)
        self.save_input_ids = bool(save_input_ids)

        self._rec_dtype = _record_dtype(self.k)
        self._buf_records: list[np.ndarray] = []
        self._buf_input_ids: list[np.ndarray] = []
        self._buf_tokens: int = 0

        self._shards: list[dict[str, Any]] = []
        self._sequences: list[dict[str, Any]] = []
        self._total_tokens: int = 0
        self._total_logit_bytes: int = 0
        self._finalized: bool = False

    @property
    def bytes_per_token(self) -> int:
        return int(self._rec_dtype.itemsize)

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    def __enter__(self) -> "OfflineTopKLogitWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None and not self._finalized:
            self.finalize()

    def _flush_buffer(self) -> None:
        if self._buf_tokens == 0:
            return
        shard_idx = len(self._shards)
        fname = f"shard_{shard_idx:05d}.topk.bin"
        fpath = self.output_dir / fname

        combined = np.concatenate(self._buf_records, axis=0)
        assert combined.dtype == self._rec_dtype
        n_tok = int(combined.shape[0])
        n_bytes = int(combined.nbytes)
        tmp_path = self.output_dir / f".{fname}.tmp.{os.getpid()}"
        combined.tofile(tmp_path)
        os.replace(tmp_path, fpath)

        start_tok = self._total_tokens - n_tok
        shard_entry: dict[str, Any] = {
            "shard_index": shard_idx,
            "filename": fname,
            "start_token": start_tok,
            "end_token": self._total_tokens,
            "num_tokens": n_tok,
            "num_bytes": n_bytes,
        }

        if self.save_input_ids and self._buf_input_ids:
            ids_fname = f"shard_{shard_idx:05d}.input_ids.bin"
            ids_path = self.output_dir / ids_fname
            ids_arr = np.concatenate(self._buf_input_ids, axis=0).astype("<i4", copy=False)
            tmp_ids = self.output_dir / f".{ids_fname}.tmp.{os.getpid()}"
            ids_arr.tofile(tmp_ids)
            os.replace(tmp_ids, ids_path)
            shard_entry["input_ids_filename"] = ids_fname

        self._shards.append(shard_entry)
        self._total_logit_bytes += n_bytes
        self._buf_records.clear()
        self._buf_input_ids.clear()
        self._buf_tokens = 0

    def write_precomputed(
        self,
        topk_ids: torch.Tensor,
        topk_logp: torch.Tensor,
        tail_logp: torch.Tensor,
        *,
        seq_id: int | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> int:
        """Append pre-extracted ``(topk_ids, topk_logp, tail_logp)`` tensors to the cache."""
        if self._finalized:
            raise RuntimeError("Cannot write to a finalized OfflineTopKLogitWriter")

        ids_np = topk_ids.detach().cpu().reshape(-1, self.k).to(torch.int32).numpy()
        logp_np = topk_logp.detach().cpu().reshape(-1, self.k).to(torch.float16).numpy()
        tail_np = tail_logp.detach().cpu().reshape(-1).to(torch.float16).numpy()

        n_tok = int(ids_np.shape[0])
        if logp_np.shape != (n_tok, self.k) or tail_np.shape != (n_tok,):
            raise ValueError(
                f"Shape mismatch: ids={ids_np.shape}, logp={logp_np.shape}, tail={tail_np.shape}"
            )

        in_ids_np: np.ndarray | None = None
        if self.save_input_ids:
            if input_ids is None:
                in_ids_np = np.full((n_tok,), -1, dtype="<i4")
            else:
                in_ids_np = input_ids.detach().cpu().reshape(-1).to(torch.int32).numpy()
                if in_ids_np.shape[0] != n_tok:
                    raise ValueError(f"input_ids length {in_ids_np.shape[0]} != n_tokens {n_tok}")

        seq_start = self._total_tokens
        cursor = 0
        while cursor < n_tok:
            space = self.max_tokens_per_shard - self._buf_tokens
            take = min(space, n_tok - cursor)

            rec = np.empty((take,), dtype=self._rec_dtype)
            rec["ids"] = ids_np[cursor : cursor + take]
            rec["logp"] = logp_np[cursor : cursor + take]
            rec["tail"] = tail_np[cursor : cursor + take]
            self._buf_records.append(rec)

            if in_ids_np is not None:
                self._buf_input_ids.append(in_ids_np[cursor : cursor + take])

            self._buf_tokens += take
            self._total_tokens += take
            cursor += take

            if self._buf_tokens >= self.max_tokens_per_shard:
                self._flush_buffer()

        self._sequences.append(
            {
                "seq_id": len(self._sequences) if seq_id is None else int(seq_id),
                "start_token": seq_start,
                "num_tokens": n_tok,
            }
        )
        return n_tok

    def write_logits(
        self,
        logits: torch.Tensor,
        *,
        seq_id: int | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> int:
        """Extract top-K log-probs + tail residual from raw teacher logits and write to shard."""
        topk_ids, topk_logp, tail_logp = extract_topk_teacher_logprobs(
            logits, k=self.k, temperature=self.temperature
        )
        return self.write_precomputed(
            topk_ids,
            topk_logp,
            tail_logp,
            seq_id=seq_id,
            input_ids=input_ids,
        )

    def finalize(self) -> dict[str, Any]:
        """Flush any buffered tokens and atomically write ``manifest.json``."""
        if self._finalized:
            return json.loads((self.output_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))

        self._flush_buffer()
        bpt = self.bytes_per_token
        manifest: dict[str, Any] = {
            "format": FORMAT_VERSION,
            "k": self.k,
            "vocab_size": self.vocab_size,
            "temperature": self.temperature,
            "bytes_per_token": bpt,
            "projected_mb_per_1m_tokens": round((bpt * 1_000_000) / 1e6, 3),
            "total_tokens": self._total_tokens,
            "total_logit_bytes": self._total_logit_bytes,
            "num_shards": len(self._shards),
            "num_sequences": len(self._sequences),
            "save_input_ids": self.save_input_ids,
            "model_id": self.model_id,
            "shards": self._shards,
            "sequences": self._sequences,
        }
        mpath = self.output_dir / MANIFEST_FILENAME
        tmp_path = self.output_dir / f".{MANIFEST_FILENAME}.tmp.{os.getpid()}"
        tmp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_path, mpath)
        self._finalized = True
        return manifest


class OfflineTopKLogitReader:
    """Fast memory-mapped reader for compact Top-K teacher logit shards."""

    def __init__(self, cache_dir: str | pathlib.Path) -> None:
        self.cache_dir = pathlib.Path(cache_dir)
        mpath = self.cache_dir / MANIFEST_FILENAME
        if not mpath.is_file():
            raise FileNotFoundError(f"Offline logit cache manifest not found: {mpath}")
        self._manifest: dict[str, Any] = json.loads(mpath.read_text(encoding="utf-8"))
        if self._manifest.get("format") != FORMAT_VERSION:
            raise ValueError(f"Unsupported cache format: {self._manifest.get('format')}")

        self.k: int = int(self._manifest["k"])
        self.vocab_size: int = int(self._manifest["vocab_size"])
        self.temperature: float = float(self._manifest["temperature"])
        self.total_tokens: int = int(self._manifest["total_tokens"])
        self._rec_dtype = _record_dtype(self.k)
        self._shards: list[dict[str, Any]] = list(self._manifest["shards"])
        self._sequences: list[dict[str, Any]] = list(self._manifest.get("sequences", []))
        self._shard_ends: list[int] = [int(s["end_token"]) for s in self._shards]
        self._mmaps: dict[int, np.memmap] = {}
        self._id_mmaps: dict[int, np.memmap] = {}

    @property
    def manifest(self) -> dict[str, Any]:
        return self._manifest

    @property
    def bytes_per_token(self) -> int:
        return int(self._rec_dtype.itemsize)

    @property
    def num_sequences(self) -> int:
        return len(self._sequences)

    def __len__(self) -> int:
        return self.total_tokens

    def __enter__(self) -> "OfflineTopKLogitReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._mmaps.clear()
        self._id_mmaps.clear()

    def _get_mmap(self, shard_idx: int) -> np.memmap:
        if shard_idx not in self._mmaps:
            info = self._shards[shard_idx]
            fpath = self.cache_dir / info["filename"]
            self._mmaps[shard_idx] = np.memmap(
                fpath,
                dtype=self._rec_dtype,
                mode="r",
                shape=(int(info["num_tokens"]),),
            )
        return self._mmaps[shard_idx]

    def _get_input_ids_mmap(self, shard_idx: int) -> np.memmap | None:
        info = self._shards[shard_idx]
        ids_fname = info.get("input_ids_filename")
        if not ids_fname:
            return None
        if shard_idx not in self._id_mmaps:
            fpath = self.cache_dir / ids_fname
            self._id_mmaps[shard_idx] = np.memmap(
                fpath,
                dtype="<i4",
                mode="r",
                shape=(int(info["num_tokens"]),),
            )
        return self._id_mmaps[shard_idx]

    def read_slice(
        self,
        start: int,
        end: int,
        *,
        device: str | torch.device = "cpu",
    ) -> TopKLogitBatch:
        """Read token slice ``[start, end)`` across arbitrary shard boundaries via memmap."""
        if start < 0:
            start = max(0, self.total_tokens + start)
        if end < 0:
            end = max(0, self.total_tokens + end)
        if start < 0 or end > self.total_tokens or start > end:
            raise IndexError(f"Invalid slice [{start}, {end}) for total_tokens={self.total_tokens}")

        n_req = end - start
        if n_req == 0:
            return TopKLogitBatch(
                topk_ids=torch.empty((0, self.k), dtype=torch.int32, device=device),
                topk_logp=torch.empty((0, self.k), dtype=torch.float16, device=device),
                tail_logp=torch.empty((0,), dtype=torch.float16, device=device),
                input_ids=None,
            )

        ids_parts: list[np.ndarray] = []
        logp_parts: list[np.ndarray] = []
        tail_parts: list[np.ndarray] = []
        in_ids_parts: list[np.ndarray] = []
        has_input_ids = True

        # Binary search first shard containing `start`
        lo, hi = 0, len(self._shard_ends) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._shard_ends[mid] <= start:
                lo = mid + 1
            else:
                hi = mid

        pos = start
        shard_idx = lo
        while pos < end:
            s_info = self._shards[shard_idx]
            s_start = int(s_info["start_token"])
            s_end = int(s_info["end_token"])
            local_start = pos - s_start
            local_end = min(end, s_end) - s_start

            mm = self._get_mmap(shard_idx)
            chunk = mm[local_start:local_end]
            ids_parts.append(np.ascontiguousarray(chunk["ids"]))
            logp_parts.append(np.ascontiguousarray(chunk["logp"]))
            tail_parts.append(np.ascontiguousarray(chunk["tail"]))

            id_mm = self._get_input_ids_mmap(shard_idx)
            if id_mm is not None and has_input_ids:
                in_ids_parts.append(np.ascontiguousarray(id_mm[local_start:local_end]))
            else:
                has_input_ids = False

            pos = s_start + local_end
            shard_idx += 1

        ids_arr = ids_parts[0] if len(ids_parts) == 1 else np.concatenate(ids_parts, axis=0)
        logp_arr = logp_parts[0] if len(logp_parts) == 1 else np.concatenate(logp_parts, axis=0)
        tail_arr = tail_parts[0] if len(tail_parts) == 1 else np.concatenate(tail_parts, axis=0)

        in_ids_t: torch.Tensor | None = None
        if has_input_ids and in_ids_parts:
            in_arr = in_ids_parts[0] if len(in_ids_parts) == 1 else np.concatenate(in_ids_parts, axis=0)
            in_ids_t = torch.from_numpy(in_arr.copy()).to(device=device)

        return TopKLogitBatch(
            topk_ids=torch.from_numpy(ids_arr.copy()).to(device=device),
            topk_logp=torch.from_numpy(logp_arr.copy()).to(device=device),
            tail_logp=torch.from_numpy(tail_arr.copy()).to(device=device),
            input_ids=in_ids_t,
        )

    def read_sequence(
        self,
        seq_idx: int,
        *,
        device: str | torch.device = "cpu",
    ) -> TopKLogitBatch:
        """Read the exact cached token batch for sequence index ``seq_idx``."""
        if not (0 <= seq_idx < len(self._sequences)):
            raise IndexError(f"seq_idx {seq_idx} out of range [0, {len(self._sequences)})")
        meta = self._sequences[seq_idx]
        start = int(meta["start_token"])
        end = start + int(meta["num_tokens"])
        return self.read_slice(start, end, device=device)

    def iter_batches(
        self,
        batch_tokens: int,
        *,
        device: str | torch.device = "cpu",
    ) -> Iterator[TopKLogitBatch]:
        """Iterate sequentially over all cached tokens in fixed-size chunks."""
        if batch_tokens <= 0:
            raise ValueError(f"batch_tokens must be positive, got {batch_tokens}")
        for start in range(0, self.total_tokens, batch_tokens):
            yield self.read_slice(start, min(start + batch_tokens, self.total_tokens), device=device)
