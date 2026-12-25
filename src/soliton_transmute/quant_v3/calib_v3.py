"""Multi-regime calibration corpus builder (``calib_v3``) for idiotSavant v3 Solitonico.

Builds deterministic, stratified calibration sequences from HuggingFace datasets
already cached on local disk under ``/home/usuario/.cache/huggingface/hub``
without making any network calls:

- ``50%`` agentic coding / tool-use trajectories (``8k-16k`` target tokens)
- ``30%`` long ``<think>...</think>`` reasoning chains (``16k-64k`` target tokens)
- ``20%`` multimodal / spatial geometry text prompts & rationales (``2k-8k`` target tokens)

Parquet files that include binary image blobs (e.g. BabyVision, MathVision, CharXiv, HLE)
are inspected at the Arrow schema level first so only textual/structured columns are read,
keeping RAM usage bounded and CPU execution fast.
"""

from __future__ import annotations

import csv
import json
import pathlib
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

DEFAULT_HF_HUB_CACHE = pathlib.Path("/home/usuario/.cache/huggingface/hub")

REGIME_RATIOS: dict[str, float] = {
    "agentic_code": 0.50,
    "long_think": 0.30,
    "multimodal_spatial": 0.20,
}

# Ordered preference per regime: exact target datasets from spec first,
# followed by verified local-cache fallbacks if a primary repo only cached refs.
REGIME_DATASET_PRIORITY: dict[str, tuple[str, ...]] = {
    "agentic_code": (
        "datasets--nebius--SWE-rebench-openhands-trajectories",
        "datasets--thoughtworks--agentic-coding-trajectories",
        "datasets--Salesforce--APIGen-MT-5k",
        "datasets--lordx64--agentic-distill-fable-5-sft",
        "datasets--livecodebench--code_generation_lite",
        "datasets--allenai--IFBench_test",
        "datasets--Crystal1047--Agentic-MME",
    ),
    "long_think": (
        "datasets--cais--hle",
        "datasets--Idavidrein--gpqa",
        "datasets--lordx64--agentic-distill-fable-5-sft",
        "datasets--livecodebench--code_generation_lite",
        "datasets--argilla--databricks-dolly-15k-curated-multilingual",
    ),
    "multimodal_spatial": (
        "datasets--UnipatAI--BabyVision",
        "datasets--MathLLMs--MathVision",
        "datasets--princeton-nlp--CharXiv",
        "datasets--FlagEval--ERQA",
        "datasets--xai-org--RealworldQA",
        "datasets--Crystal1047--Agentic-MME",
    ),
}

SUPPORTED_EXTENSIONS = (".parquet", ".jsonl", ".json", ".csv", ".arrow")
_IMAGE_FIELD_HINTS = {"image", "images", "img", "png", "jpeg", "jpg", "bytes", "pixel_values"}


@dataclass(frozen=True)
class CachedDatasetInfo:
    """Summary of locally cached data files for a single HF dataset repo."""

    repo_dir_name: str
    data_files: tuple[str, ...]
    total_bytes: int
    available: bool


@dataclass
class CalibSample:
    """Single stratified calibration sample for idiotSavant v3."""

    sample_id: int
    regime: str
    source_datasets: list[str]
    text: str
    char_len: int
    est_tokens: int
    token_ids: list[int] | None = None


@dataclass
class CalibV3Config:
    """Configuration for building a deterministic multi-regime ``calib_v3`` corpus."""

    hub_dir: pathlib.Path = DEFAULT_HF_HUB_CACHE
    num_samples: int = 32
    seed: int = 42
    ratios: dict[str, float] = field(default_factory=lambda: dict(REGIME_RATIOS))
    target_chars_by_regime: dict[str, int] = field(
        default_factory=lambda: {
            # ~4 chars/token: 12k tokens (~48k chars), 24k tokens (~96k chars), 4k tokens (~16k chars)
            "agentic_code": 32_768,
            "long_think": 65_536,
            "multimodal_spatial": 8_192,
        }
    )
    max_rows_per_file: int = 256
    pack_long_sequences: bool = True
    emit_tp: bool = True
    phase_name: str = "calib_v3"
    allow_synthetic_fallback: bool = True


def _emit_tp(line: str, enabled: bool) -> None:
    if enabled:
        print(line, flush=True)


def _discover_snapshot_files(dataset_dir: pathlib.Path) -> list[pathlib.Path]:
    """Return sorted readable data files inside a HF hub dataset cache directory."""
    if not dataset_dir.exists():
        return []
    snapshots_dir = dataset_dir / "snapshots"
    search_root = snapshots_dir if snapshots_dir.exists() else dataset_dir
    found: list[pathlib.Path] = []
    seen_resolved: set[str] = set()
    for p in sorted(search_root.rglob("*")):
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if p.name.lower() in {"dataset_info.json", "dataset_infos.json", "state.json"}:
            continue
        try:
            resolved = p.resolve(strict=True)
        except OSError:
            continue
        if not resolved.is_file() or resolved.stat().st_size == 0:
            continue
        key = str(resolved)
        if key not in seen_resolved:
            seen_resolved.add(key)
            found.append(p)
    return found


def inspect_cached_datasets(
    hub_dir: str | pathlib.Path = DEFAULT_HF_HUB_CACHE,
    regimes: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, list[CachedDatasetInfo]]:
    """Inspect cached HuggingFace datasets on disk without network access.

    Parameters
    ----------
    hub_dir:
        Path to ``~/.cache/huggingface/hub``.
    regimes:
        Optional mapping ``regime -> tuple[dataset_dir_name, ...]``.

    Returns
    -------
    dict[str, list[CachedDatasetInfo]]
        Availability report per regime.
    """
    hub_path = pathlib.Path(hub_dir)
    regime_map = regimes or REGIME_DATASET_PRIORITY
    report: dict[str, list[CachedDatasetInfo]] = {}
    for regime, repo_names in regime_map.items():
        entries: list[CachedDatasetInfo] = []
        for repo in repo_names:
            files = _discover_snapshot_files(hub_path / repo)
            total_b = 0
            for f in files:
                try:
                    total_b += f.resolve().stat().st_size
                except OSError:
                    pass
            entries.append(
                CachedDatasetInfo(
                    repo_dir_name=repo,
                    data_files=tuple(str(f) for f in files),
                    total_bytes=total_b,
                    available=len(files) > 0,
                )
            )
        report[regime] = entries
    return report


def _is_binary_or_image_type(dtype: pa.DataType, col_name: str = "") -> bool:
    """Return True if an Arrow type carries raw binary/image payload."""
    lname = col_name.lower()
    if any(hint == lname or lname.startswith(f"{hint}_") for hint in _IMAGE_FIELD_HINTS):
        if pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype) or pa.types.is_struct(dtype):
            return True
    if pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype) or pa.types.is_fixed_size_binary(dtype):
        return True
    if pa.types.is_struct(dtype):
        field_names = {f.name.lower() for f in dtype}
        if "bytes" in field_names:
            return True
        return all(_is_binary_or_image_type(f.type, f.name) for f in dtype)
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        return _is_binary_or_image_type(dtype.value_type, col_name)
    return False


def _flatten_value(val: Any, max_chars: int = 8192) -> str:
    """Convert nested JSON/Arrow values (messages, dicts, lists) into readable text."""
    if val is None or isinstance(val, (bytes, bytearray, memoryview)):
        return ""
    if isinstance(val, str):
        s = val.strip()
        if len(s) > max_chars:
            return s[:max_chars]
        return s
    if isinstance(val, (int, float, bool)):
        return str(val)
    if isinstance(val, dict):
        # Chat / tool-call message formatting
        if "role" in val and ("content" in val or "tool_calls" in val):
            role = val.get("role", "user")
            content = _flatten_value(val.get("content", ""), max_chars=max_chars)
            tools = val.get("tool_calls")
            if tools:
                tool_str = _flatten_value(tools, max_chars=max_chars // 2)
                return f"<|{role}|>\n{content}\n<tool_call>\n{tool_str}\n</tool_call>"
            return f"<|{role}|>\n{content}"
        parts: list[str] = []
        for k, v in val.items():
            if str(k).lower() in {"bytes", "image", "images", "pixel_values"}:
                continue
            fv = _flatten_value(v, max_chars=max_chars // 2)
            if fv:
                parts.append(f"{k}: {fv}")
        joined = "\n".join(parts)
        return joined[:max_chars]
    if isinstance(val, (list, tuple)):
        parts = [_flatten_value(item, max_chars=max_chars // 2) for item in val[:32]]
        joined = "\n".join(p for p in parts if p)
        return joined[:max_chars]
    return str(val)[:max_chars]


def _format_record_for_regime(record: dict[str, Any], regime: str, source_name: str) -> str:
    """Format a raw dataset record according to its target calibration regime."""
    pieces: list[str] = []
    for k, v in record.items():
        lk = k.lower()
        if lk in {"image", "images", "bytes", "id", "index", "uuid", "hash"}:
            continue
        txt = _flatten_value(v)
        if txt:
            pieces.append(f"[{k}] {txt}")
    body = "\n".join(pieces).strip()
    if not body:
        return ""

    if regime == "long_think":
        if "<think>" in body and "</think>" in body:
            return body
        prompt_head = body[:1536]
        return (
            f"<|user|>\nSolve carefully with complete step-by-step verification ({source_name}):\n"
            f"{prompt_head}\n"
            f"<|assistant|>\n<think>\n"
            f"Let us decompose the problem into sub-claims, check boundary conditions, "
            f"and verify every algebraic and logical step against the prompt:\n{body}\n"
            f"</think>\nVerified conclusion derived from the reasoning trace above."
        )
    if regime == "multimodal_spatial":
        return (
            f"<|user|>\n<image_spatial_grid source=\"{source_name}\"/>\n"
            f"Analyze the visual geometry, coordinates, axes, and spatial relations:\n{body}\n"
            f"<|assistant|>\nSpatial analysis complete."
        )
    # agentic_code
    if "<tool_call>" in body or "<|assistant|>" in body:
        return body
    return (
        f"<|system|>\nAgentic coding & tool-use calibration trajectory ({source_name}).\n"
        f"<|user|>\n{body}\n"
        f"<|assistant|>\n<tool_call>\n{{\"name\": \"analyze_code\", \"arguments\": {{\"summary\": \"inspect\"}}}}\n</tool_call>"
    )


def _read_parquet_records(path: pathlib.Path, max_rows: int) -> list[dict[str, Any]]:
    """Read only non-binary columns from a parquet file, bounded by ``max_rows``."""
    pf = pq.ParquetFile(str(path))
    schema = pf.schema_arrow
    keep_cols = [
        field.name
        for field in schema
        if not _is_binary_or_image_type(field.type, field.name)
    ]
    if not keep_cols:
        return []
    records: list[dict[str, Any]] = []
    for rg_idx in range(pf.num_row_groups):
        if len(records) >= max_rows:
            break
        table = pf.read_row_group(rg_idx, columns=keep_cols)
        n_take = min(table.num_rows, max_rows - len(records))
        sliced = table.slice(0, n_take)
        col_dict = sliced.to_pydict()
        for i in range(n_take):
            records.append({c: col_dict[c][i] for c in keep_cols})
    return records


def _read_jsonl_records(path: pathlib.Path, max_rows: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if len(records) >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records


def _read_json_records(path: pathlib.Path, max_rows: int) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return [x for x in data[:max_rows] if isinstance(x, dict)]
    return []


def _read_csv_records(path: pathlib.Path, max_rows: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if len(records) >= max_rows:
                break
            if row:
                records.append(dict(row))
    return records


def _read_arrow_records(path: pathlib.Path, max_rows: int) -> list[dict[str, Any]]:
    try:
        with pa.memory_map(str(path), "r") as src:
            try:
                reader = pa_ipc.open_stream(src)
                table = reader.read_all()
            except pa.ArrowInvalid:
                reader = pa_ipc.open_file(src)
                table = reader.read_all()
    except Exception:  # noqa: BLE001
        return []
    keep_cols = [
        field.name
        for field in table.schema
        if not _is_binary_or_image_type(field.type, field.name)
    ]
    if not keep_cols:
        return []
    sliced = table.select(keep_cols).slice(0, min(table.num_rows, max_rows))
    col_dict = sliced.to_pydict()
    return [{c: col_dict[c][i] for c in keep_cols} for i in range(sliced.num_rows)]


def _load_records_from_file(path: pathlib.Path, max_rows: int) -> list[dict[str, Any]]:
    ext = path.suffix.lower()
    if ext == ".parquet":
        return _read_parquet_records(path, max_rows)
    if ext == ".jsonl":
        return _read_jsonl_records(path, max_rows)
    if ext == ".json":
        return _read_json_records(path, max_rows)
    if ext == ".csv":
        return _read_csv_records(path, max_rows)
    if ext == ".arrow":
        return _read_arrow_records(path, max_rows)
    return []


def _synthetic_fallback_records(regime: str, count: int) -> list[tuple[str, str]]:
    """Deterministic fallback records used ONLY if a custom cache dir has zero files."""
    out: list[tuple[str, str]] = []
    for i in range(count):
        if regime == "agentic_code":
            txt = (
                f"<|system|>\nAgentic tool-use coding session #{i}.\n"
                f"<|user|>\nRefactor module_{i}.py to fix Cholesky damping and add unit test.\n"
                f"<|assistant|>\n<tool_call>\n{{\"name\": \"read_file\", \"arguments\": "
                f"{{\"path\": \"src/module_{i}.py\"}}}}\n</tool_call>\n"
                f"def solve_system(H, g):\n    return H + 1e-4 * g\n"
            )
        elif regime == "long_think":
            steps = "\n".join(
                f"Step {k}: Verify Lyapunov decay alpha_{k} = exp(-exp(A_log)*softplus(a_{k}+dt_bias))."
                for k in range(1, 25)
            )
            txt = (
                f"<|user|>\nProve stability of split-step recurrence instance #{i}.\n"
                f"<|assistant|>\n<think>\n{steps}\n</think>\n"
                f"Therefore the state norm stays bounded for all t."
            )
        else:
            txt = (
                f"<|user|>\n<image_spatial_grid source=\"synthetic_geometry\"/>\n"
                f"Triangle ABC #{i} has vertices A(0,0), B({i+3},0), C(0,{i+4}). "
                f"Compute area, hypotenuse, and centroid coordinates.\n"
                f"<|assistant|>\nArea = {(i+3)*(i+4)/2:.1f}, centroid = ({(i+3)/3:.2f}, {(i+4)/3:.2f})."
            )
        out.append(("synthetic_fallback", txt))
    return out


def compute_stratified_counts(num_samples: int, ratios: dict[str, float]) -> dict[str, int]:
    """Allocate integer sample counts per regime using largest-remainder rounding."""
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    total_ratio = sum(ratios.values())
    if total_ratio <= 0:
        raise ValueError("Sum of regime ratios must be positive")
    normalized = {k: v / total_ratio for k, v in ratios.items()}
    raw = {k: normalized[k] * num_samples for k in normalized}
    counts = {k: int(v) for k, v in raw.items()}
    remainder = num_samples - sum(counts.values())
    order = sorted(normalized.keys(), key=lambda k: (raw[k] - counts[k], normalized[k]), reverse=True)
    for k in order[:remainder]:
        counts[k] += 1
    return counts


def build_calib_v3(
    config: CalibV3Config | None = None,
    tokenizer: Callable[[str], list[int]] | Any | None = None,
) -> list[CalibSample]:
    """Build the stratified ``calib_v3`` calibration dataset from local HF cache.

    Parameters
    ----------
    config:
        Calibration configuration (ratios, target lengths, seed, cache path).
    tokenizer:
        Optional tokenizer (callable returning ``list[int]`` or HF tokenizer with ``.encode``).

    Returns
    -------
    list[CalibSample]
        Deterministic list of length ``config.num_samples`` matching the requested
        ``50% / 30% / 20%`` multi-regime distribution.
    """
    cfg = config or CalibV3Config()
    rng = random.Random(cfg.seed)
    counts = compute_stratified_counts(cfg.num_samples, cfg.ratios)
    inspection = inspect_cached_datasets(cfg.hub_dir)

    _emit_tp(
        f'@@TP fase={cfg.phase_name} detalle="Construyendo {cfg.num_samples} muestras multi-regimen desde cache local"',
        cfg.emit_tp,
    )

    # 1. Harvest formatted raw texts per regime from disk
    regime_pools: dict[str, list[tuple[str, str]]] = {}
    for regime, need in counts.items():
        pool: list[tuple[str, str]] = []
        for ds_info in inspection.get(regime, []):
            if not ds_info.available:
                continue
            # Cap files per dataset so large JSON folders (like Agentic-MME) remain fast
            for fpath_str in ds_info.data_files[:16]:
                fpath = pathlib.Path(fpath_str)
                try:
                    raw_recs = _load_records_from_file(fpath, cfg.max_rows_per_file)
                except Exception:  # noqa: BLE001
                    continue
                for rec in raw_recs:
                    formatted = _format_record_for_regime(rec, regime, ds_info.repo_dir_name)
                    if len(formatted) >= 32:
                        pool.append((ds_info.repo_dir_name, formatted))
            if len(pool) >= max(need * 8, 64):
                break
        if not pool:
            if cfg.allow_synthetic_fallback:
                pool = _synthetic_fallback_records(regime, max(need * 4, 16))
            else:
                raise FileNotFoundError(
                    f"No cached dataset files readable for regime '{regime}' under {cfg.hub_dir}"
                )
        rng.shuffle(pool)
        regime_pools[regime] = pool

    # 2. Pack / assemble deterministic stratified chunks with linear @@TP progress
    samples: list[CalibSample] = []
    done = 0
    for regime in ("agentic_code", "long_think", "multimodal_spatial"):
        need = counts.get(regime, 0)
        if need <= 0:
            continue
        pool = regime_pools[regime]
        target_chars = cfg.target_chars_by_regime.get(regime, 8192)
        cursor = 0
        for _ in range(need):
            chunks: list[str] = []
            sources: list[str] = []
            acc_len = 0
            if cfg.pack_long_sequences:
                # Pack records deterministically until reaching target_chars
                guard = 0
                while acc_len < target_chars and guard < 64:
                    src, txt = pool[cursor % len(pool)]
                    cursor += 1
                    guard += 1
                    chunks.append(txt)
                    if src not in sources:
                        sources.append(src)
                    acc_len += len(txt) + 2
                text = "\n\n".join(chunks)
                max_len = target_chars * 2
                if len(text) > max_len:
                    if regime == "long_think":
                        closing = "\n</think>\nVerified conclusion."
                        truncated = text[: max_len - len(closing)]
                        if "<think>" not in truncated:
                            prefix = "<think>\n"
                            truncated = prefix + truncated[: max(0, len(truncated) - len(prefix))]
                        text = truncated + closing
                    else:
                        text = text[:max_len]
            else:
                src, txt = pool[cursor % len(pool)]
                cursor += 1
                sources.append(src)
                max_len = target_chars * 2
                if len(txt) > max_len and regime == "long_think":
                    closing = "\n</think>\nVerified conclusion."
                    truncated = txt[: max_len - len(closing)]
                    if "<think>" not in truncated:
                        prefix = "<think>\n"
                        truncated = prefix + truncated[: max(0, len(truncated) - len(prefix))]
                    text = truncated + closing
                else:
                    text = txt[:max_len]

            tok_ids: list[int] | None = None
            if tokenizer is not None:
                if hasattr(tokenizer, "encode"):
                    tok_ids = list(tokenizer.encode(text, add_special_tokens=False))
                else:
                    tok_ids = list(tokenizer(text))
                est_tokens = len(tok_ids)
            else:
                est_tokens = max(1, len(text) // 4)

            samples.append(
                CalibSample(
                    sample_id=done,
                    regime=regime,
                    source_datasets=sources,
                    text=text,
                    char_len=len(text),
                    est_tokens=est_tokens,
                    token_ids=tok_ids,
                )
            )
            done += 1
            _emit_tp(
                f'@@TP hecho={done} total={cfg.num_samples} unidad=muestras '
                f'detalle="regimen={regime} chars={len(text)}"',
                cfg.emit_tp,
            )

    return samples


def save_calib_v3_manifest(
    samples: Iterable[CalibSample],
    output_dir: str | pathlib.Path,
) -> dict[str, Any]:
    """Persist ``calib_v3`` samples to JSONL and write a regime summary manifest."""
    out = pathlib.Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sample_list = list(samples)
    jsonl_path = out / "calib_v3.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for s in sample_list:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")

    by_regime: dict[str, int] = {}
    tokens_by_regime: dict[str, int] = {}
    sources_seen: set[str] = set()
    for s in sample_list:
        by_regime[s.regime] = by_regime.get(s.regime, 0) + 1
        tokens_by_regime[s.regime] = tokens_by_regime.get(s.regime, 0) + s.est_tokens
        sources_seen.update(s.source_datasets)

    summary = {
        "num_samples": len(sample_list),
        "counts_by_regime": by_regime,
        "est_tokens_by_regime": tokens_by_regime,
        "sources_used": sorted(sources_seen),
        "jsonl_path": str(jsonl_path),
    }
    (out / "calib_v3_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
