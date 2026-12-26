#!/usr/bin/env python3
"""Build mixed 50/50 calibration corpus for Qwen3.8-27B Soliton-VL + Super-KV transmutation.

Mixes:
  - 50% real agentic coding sequences from
    `/home/usuario/Proyectos/hf/qwen3.8_27b_idiotSavant_sm_86/reproducir/calib_256x4096.npy`
  - 50% general/long-reasoning sequences from HuggingFace `mlabonne/open-perfectblend`
    (tokenized with Qwen3.8-27B's tokenizer & chat template, streaming so only the needed
    rows are downloaded). If HuggingFace is unreachable/throttled, falls back cleanly to
    local `outputs/calib_v3_27b.jsonl` (long_think + multimodal_spatial + agentic) and logs
    the exact fallback source and mix ratio.

Outputs:
  - `/home/usuario/proyectos/soliton-transmute/outputs/calib_27b_mix_agent_perfectblend.npy`
    (`int32`, shape `[num_seqs, seq_len]`, default `64 x 2048`)
  - Sidecar JSON manifest `<out>.json` with exact mix ratio, source provenance, and token stats.

Emits linear `@@TP` progress telemetry compatible with `testspane-run`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = pathlib.Path("/home/usuario/proyectos/soliton-transmute")
DEFAULT_AGENT_NPY = pathlib.Path(
    "/home/usuario/Proyectos/hf/qwen3.8_27b_idiotSavant_sm_86/reproducir/calib_256x4096.npy"
)
DEFAULT_FALLBACK_JSONL = ROOT / "outputs" / "calib_v3_27b.jsonl"
DEFAULT_TOKENIZER_DIR = pathlib.Path("/home/usuario/Proyectos/models-cache/qwen3.8_27b_uncensored_bf16")
DEFAULT_OUT_NPY = ROOT / "outputs" / "calib_27b_mix_agent_perfectblend.npy"


def _tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build 50/50 agentic + open-perfectblend calibration .npy for 27B.")
    p.add_argument("--num-seqs", type=int, default=64, help="Total calibration sequences (default: 64).")
    p.add_argument("--seq-len", type=int, default=2048, help="Tokens per sequence (default: 2048).")
    p.add_argument("--agent-npy", type=pathlib.Path, default=DEFAULT_AGENT_NPY)
    p.add_argument("--fallback-jsonl", type=pathlib.Path, default=DEFAULT_FALLBACK_JSONL)
    p.add_argument("--tokenizer-dir", type=pathlib.Path, default=DEFAULT_TOKENIZER_DIR)
    p.add_argument("--out-npy", type=pathlib.Path, default=DEFAULT_OUT_NPY)
    p.add_argument("--hf-dataset", type=str, default="mlabonne/open-perfectblend")
    p.add_argument("--hf-timeout-s", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def _extract_messages(row: dict[str, Any]) -> list[dict[str, str]] | None:
    """Normalize common chat schemas (`conversations`, `messages`, `prompt`/`response`, `text`)."""
    convs = row.get("conversations") or row.get("messages")
    if isinstance(convs, list) and convs:
        msgs: list[dict[str, str]] = []
        for turn in convs:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("from") or "user").lower()
            if role in ("human", "user"):
                role = "user"
            elif role in ("gpt", "assistant", "model"):
                role = "assistant"
            elif role == "system":
                role = "system"
            else:
                role = "user"
            content = str(turn.get("content") or turn.get("value") or "").strip()
            if content:
                msgs.append({"role": role, "content": content})
        if msgs:
            return msgs
    txt = row.get("text")
    if isinstance(txt, str) and txt.strip():
        return [{"role": "user", "content": txt.strip()}]
    return None


def _tokenize_chat_row(tok: Any, msgs: list[dict[str, str]]) -> list[int]:
    try:
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
        if isinstance(ids, dict) and "input_ids" in ids:
            ids = ids["input_ids"]
        return [int(x) for x in ids]
    except Exception:  # noqa: BLE001
        joined = "\n\n".join(f"{m['role']}: {m['content']}" for m in msgs)
        return [int(x) for x in tok.encode(joined, add_special_tokens=False)]


def _fetch_open_perfectblend_sequences(
    tok: Any,
    dataset_name: str,
    want_seqs: int,
    seq_len: int,
    timeout_s: float,
    progress_offset: int,
    total_seqs: int,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Fetch `mlabonne/open-perfectblend` via `huggingface_hub` + `pyarrow.parquet` (or `datasets` if installed)."""
    t0 = time.monotonic()
    eos = int(tok.eos_token_id) if tok.eos_token_id is not None else 248044
    seqs: list[list[int]] = []
    buf: list[int] = []
    rows_read = 0
    method = "huggingface_hub_parquet"
    parquet_used: str | None = None

    def _consume_row(row: dict[str, Any]) -> bool:
        nonlocal rows_read, buf
        msgs = _extract_messages(row)
        rows_read += 1
        if not msgs:
            return False
        ids = _tokenize_chat_row(tok, msgs)
        if not ids:
            return False
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= seq_len and len(seqs) < want_seqs:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]
            _tp(
                f'hecho={progress_offset + len(seqs)} total={total_seqs} unidad=secuencias '
                f'detalle="HF {dataset_name}: {len(seqs)}/{want_seqs} ({rows_read} filas)"'
            )
        return len(seqs) >= want_seqs

    from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    api = HfApi()
    files = api.list_repo_files(dataset_name, repo_type="dataset")
    parquets = sorted(f for f in files if f.endswith(".parquet"))
    if not parquets:
        raise FileNotFoundError(f"No .parquet files found in HF dataset {dataset_name}")

    # Download only the first parquet shard (plenty for 32-64 x 2048 sequences!)
    parquet_used = parquets[0]
    _tp(
        f'hecho={progress_offset} total={total_seqs} unidad=secuencias '
        f'detalle="Descargando {dataset_name}/{parquet_used}"'
    )
    local_pq = hf_hub_download(repo_id=dataset_name, filename=parquet_used, repo_type="dataset")
    pf = pq.ParquetFile(local_pq)

    for batch in pf.iter_batches(batch_size=64):
        rows = batch.to_pylist()
        for row in rows:
            if _consume_row(row):
                break
        if len(seqs) >= want_seqs or (time.monotonic() - t0) > timeout_s * 3.0:
            break

    meta = {
        "source": f"hf:{dataset_name}",
        "method": method,
        "parquet_file": parquet_used,
        "rows_read": rows_read,
        "seqs_obtained": len(seqs),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    return seqs, meta


def _fallback_jsonl_sequences(
    tok: Any,
    jsonl_path: pathlib.Path,
    want_seqs: int,
    seq_len: int,
    progress_offset: int,
    total_seqs: int,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Fallback to local stratified `calib_v3_27b.jsonl` (1 seq per distinct record for max diversity)."""
    eos = int(tok.eos_token_id) if tok.eos_token_id is not None else 248044
    by_reg: dict[str, list[str]] = {"long_think": [], "multimodal_spatial": [], "agentic_code": []}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            txt = str(rec.get("text", "")).strip()
            if txt:
                by_reg.setdefault(str(rec.get("regime", "long_think")), []).append(txt)

    # Interleave long_think + multimodal_spatial + agentic_code (distinct records)
    ordered_texts: list[str] = []
    pools = [by_reg.get("long_think", []), by_reg.get("multimodal_spatial", []), by_reg.get("agentic_code", [])]
    max_len = max((len(p) for p in pools), default=0)
    for i in range(max_len):
        for p in pools:
            if i < len(p):
                ordered_texts.append(p[i])
    if not ordered_texts:
        raise RuntimeError(f"Fallback JSONL {jsonl_path} yielded 0 texts")

    seqs: list[list[int]] = []
    idx = 0
    while len(seqs) < want_seqs:
        txt = ordered_texts[idx % len(ordered_texts)]
        idx += 1
        ids = [int(x) for x in tok.encode(txt, add_special_tokens=False)]
        if not ids:
            continue
        while len(ids) < seq_len:
            ids.append(eos)
            ids.extend(ids[: seq_len - len(ids)])
        seqs.append(ids[:seq_len])
        _tp(
            f'hecho={progress_offset + len(seqs)} total={total_seqs} unidad=secuencias '
            f'detalle="Fallback local jsonl: {len(seqs)}/{want_seqs}"'
        )

    meta = {
        "source": f"local_fallback:{jsonl_path}",
        "texts_consumed": idx,
        "seqs_obtained": len(seqs),
    }
    return seqs, meta


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    t0 = time.monotonic()

    n_total = int(args.num_seqs)
    seq_len = int(args.seq_len)
    n_agent = n_total // 2
    n_general = n_total - n_agent

    _tp(f'fase=calib_mix detalle="Armando corpus mixto 50/50 ({n_agent} agentic + {n_general} general) x {seq_len}"')
    _tp(f'hecho=0 total={n_total} unidad=secuencias detalle="Cargando {args.agent_npy.name}"')

    if not args.agent_npy.is_file():
        _tp(f'resultado="MAL calib_mix: falta {args.agent_npy}"')
        return 1

    agent_arr = np.load(args.agent_npy, mmap_mode="r")
    if agent_arr.ndim != 2 or agent_arr.shape[1] < seq_len:
        _tp(f'resultado="MAL calib_mix: shape invalido {agent_arr.shape} para seq_len={seq_len}"')
        return 1

    # Take first half indices [0..127] for calibration so [128..255] remain strictly disjoint for held-out eval!
    rng = np.random.default_rng(args.seed)
    max_cal_idx = min(128, agent_arr.shape[0])
    chosen_idx = rng.choice(max_cal_idx, size=n_agent, replace=(n_agent > max_cal_idx))
    chosen_idx = np.sort(chosen_idx)

    agent_seqs: list[list[int]] = []
    for i, row_idx in enumerate(chosen_idx):
        # Slice [0:seq_len] (preserving system/prompt prefix + code reasoning)
        seq = agent_arr[int(row_idx), :seq_len].astype(np.int32).tolist()
        agent_seqs.append(seq)
        if (i + 1) % 8 == 0 or (i + 1) == n_agent:
            _tp(
                f'hecho={i + 1} total={n_total} unidad=secuencias '
                f'detalle="Agentic coding: {i + 1}/{n_agent}"'
            )

    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True, trust_remote_code=False)

    general_seqs: list[list[int]] = []
    general_meta: dict[str, Any] = {}
    fallback_reason: str | None = None

    try:
        general_seqs, general_meta = _fetch_open_perfectblend_sequences(
            tok,
            args.hf_dataset,
            want_seqs=n_general,
            seq_len=seq_len,
            timeout_s=args.hf_timeout_s,
            progress_offset=n_agent,
            total_seqs=n_total,
        )
        if len(general_seqs) < n_general:
            fallback_reason = f"hf_partial:{len(general_seqs)}/{n_general}"
    except Exception as exc:  # noqa: BLE001
        fallback_reason = f"{type(exc).__name__}: {exc}"

    if len(general_seqs) < n_general:
        need = n_general - len(general_seqs)
        fb_seqs, fb_meta = _fallback_jsonl_sequences(
            tok,
            args.fallback_jsonl,
            want_seqs=need,
            seq_len=seq_len,
            progress_offset=n_agent + len(general_seqs),
            total_seqs=n_total,
        )
        general_seqs.extend(fb_seqs)
        general_meta["fallback_used"] = True
        general_meta["fallback_reason"] = fallback_reason
        general_meta["fallback_meta"] = fb_meta
    else:
        general_meta["fallback_used"] = False

    # Interleave 1:1 (agentic, general) so any prefix slice preserves 50/50 balance
    mixed_seqs: list[list[int]] = []
    source_tags: list[str] = []
    for i in range(max(len(agent_seqs), len(general_seqs))):
        if i < len(agent_seqs):
            mixed_seqs.append(agent_seqs[i])
            source_tags.append("agentic_coding")
        if i < len(general_seqs):
            mixed_seqs.append(general_seqs[i])
            source_tags.append("general_open_perfectblend" if not general_meta.get("fallback_used") else "general_fallback_jsonl")

    out_arr = np.asarray(mixed_seqs[:n_total], dtype=np.int32)
    vocab_size = int(getattr(tok, "vocab_size", 248320))
    out_arr = np.clip(out_arr, 0, max(1, vocab_size - 1)).astype(np.int32)

    args.out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_npy, out_arr)

    manifest = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "out_npy": str(args.out_npy),
        "shape": list(out_arr.shape),
        "dtype": str(out_arr.dtype),
        "total_tokens": int(out_arr.size),
        "unique_tokens": int(np.unique(out_arr).size),
        "min_token_id": int(out_arr.min()),
        "max_token_id": int(out_arr.max()),
        "mix_ratio": {
            "agentic_coding": round(len(agent_seqs) / max(1, len(out_arr)), 4),
            "general_reasoning": round(len(general_seqs) / max(1, len(out_arr)), 4),
        },
        "agentic_source": {
            "path": str(args.agent_npy),
            "row_indices": [int(x) for x in chosen_idx.tolist()],
            "heldout_disjoint_start_idx": int(max_cal_idx),
        },
        "general_source": general_meta,
        "source_tags": source_tags[:n_total],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    manifest_path = args.out_npy.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    _tp(
        f'resultado="ok calib_mix: {out_arr.shape} ({out_arr.size} tok, uniq={manifest["unique_tokens"]}, '
        f'fallback={general_meta.get("fallback_used")}, {manifest["elapsed_s"]}s)"'
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "source_tags"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
