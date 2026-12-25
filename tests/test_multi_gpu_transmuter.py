"""Tests for the Multi-GPU Out-of-Core Streaming Distributed Soliton Transmuter.

CPU tests run deterministically with ``CUDA_VISIBLE_DEVICES=""``.
Real multi-GPU CUDA tests are marked with ``@pytest.mark.skipif(torch.cuda.device_count() < 2, ...)``
for Phase 2 verification on multi-GPU hardware.
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from soliton_transmute.distributed import (  # noqa: E402
    RESUME_STATE_FILENAME,
    ActivationRelayBuffer,
    HardwareTopology,
    LayerSpec,
    LazyShardIndex,
    ModelArchSpec,
    MultiGPUTransmuteOrchestrator,
    PipelineInterruptedError,
    compute_vram_weighted_ranges,
    plan_transmutation,
)


# ---------------------------------------------------------------------------
# 1. Planner budgets: N=1,2,3,4,8 homogeneous & heterogeneous on 27B/250B/671B
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_name",
    ["qwen3.8-27b", "deepseek-250b-moe", "deepseek-671b-moe", "dense-250b"],
)
@pytest.mark.parametrize(
    "vram_list",
    [
        [24],
        [24, 24],
        [24, 24, 24],
        [24, 24, 32],
        [24, 24, 24, 24],
        [24] * 8,
    ],
)
def test_planner_budgets_homogeneous_and_heterogeneous(model_name: str, vram_list: list[int]) -> None:
    model = ModelArchSpec.preset(model_name)
    topo = HardwareTopology.from_vram_list(vram_list, host_ram_gb=64.0, free_disk_gb=350.0)
    plan = plan_transmutation(model, topo, target_bits=3.0, pull_evict=True)

    assert plan.feasible is True
    assert plan.num_gpus == len(vram_list)
    assert len(plan.partitions) == len(vram_list)

    # Strict < 16 GB/GPU on all 24 GB cards (and < 85% VRAM ceiling everywhere)
    for part in plan.partitions:
        assert part.peak_vram_gb <= part.vram_ceiling_gb
        if part.total_vram_gb <= 24.5:
            assert part.peak_vram_gb < 16.0, (
                f"{model_name} on {vram_list}: GPU {part.gpu_index} peak {part.peak_vram_gb} GB >= 16 GB"
            )

    # Exact coverage of dense rows and experts across partitions
    out_rows, _ = model.max_dense_linear_shape
    assert sum(p.num_dense_rows for p in plan.partitions) == out_rows
    if model.is_moe:
        assert sum(p.num_experts for p in plan.partitions) == model.num_routed_experts
    else:
        assert sum(p.num_experts for p in plan.partitions) == 0

    # Pull-evict strictly reduces peak disk vs keeping all raw BF16 shards
    assert plan.peak_disk_with_evict_gb < plan.peak_disk_without_evict_gb
    assert plan.disk_savings_gb > 0.0

    # Specific bounded-disk guarantees for 250B and 671B
    if model_name == "deepseek-250b-moe":
        assert plan.raw_checkpoint_gb > 480.0
        assert plan.peak_disk_without_evict_gb > 580.0
        assert plan.peak_disk_with_evict_gb < 140.0
    elif model_name == "deepseek-671b-moe":
        assert plan.raw_checkpoint_gb > 1300.0
        assert plan.peak_disk_without_evict_gb > 1550.0
        assert plan.peak_disk_with_evict_gb < 350.0


def test_planner_heterogeneous_proportional_allocation_and_relay_switch(tmp_path: pathlib.Path) -> None:
    model = ModelArchSpec.preset("deepseek-250b-moe")
    topo_het = HardwareTopology.from_vram_list([24, 24, 32], host_ram_gb=64.0, free_disk_gb=250.0)
    assert topo_het.is_heterogeneous is True

    plan = plan_transmutation(model, topo_het, target_bits=3.0)
    # GPU 2 (32 GB) must receive strictly more experts and rows than GPU 0/1 (24 GB)
    assert plan.partitions[2].num_experts > plan.partitions[0].num_experts
    assert plan.partitions[2].num_dense_rows > plan.partitions[0].num_dense_rows
    assert plan.partitions[0].num_experts == plan.partitions[1].num_experts

    # 1M calibration tokens on 32 GB Host RAM must auto-select nvme_mmap relay mode
    topo_tight_ram = HardwareTopology.from_vram_list([24, 24], host_ram_gb=32.0, free_disk_gb=250.0)
    plan_1m = plan_transmutation(model, topo_tight_ram, calib_tokens=1_048_576, target_bits=3.0)
    assert plan_1m.relay_mode == "nvme_mmap"
    assert plan_1m.relay_buffer_gb > 20.0

    # Arbitrary HF config.json parsing
    hf_cfg = {
        "model_type": "deepseek_v3",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "vocab_size": 102400,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "n_routed_experts": 64,
        "n_shared_experts": 2,
        "moe_intermediate_size": 1024,
        "num_experts_per_tok": 6,
        "first_k_dense_replace": 1,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(hf_cfg), encoding="utf-8")
    custom_spec = ModelArchSpec.from_hf_config(cfg_path)
    assert custom_spec.is_moe is True
    assert custom_spec.use_mla is True
    assert custom_spec.num_routed_experts == 64
    assert custom_spec.num_hidden_layers == 32


def test_vram_weighted_ranges_exactness() -> None:
    ranges = compute_vram_weighted_ranges(256, [24.0, 24.0, 32.0], align=1)
    assert ranges[0][0] == 0
    assert ranges[-1][1] == 256
    assert sum(b - a for a, b in ranges) == 256
    assert ranges[2][1] - ranges[2][0] > ranges[0][1] - ranges[0][0]


# ---------------------------------------------------------------------------
# 2. LazyShardIndex refcount eviction (peak_active_shards <= 2 on 12L / 6S)
# ---------------------------------------------------------------------------


def test_lazy_shard_index_refcount_eviction_12_layers_6_shards(tmp_path: pathlib.Path) -> None:
    # Build a 12-layer / 6-shard model where some layers even straddle adjacent shards
    weight_map: dict[str, str] = {}
    shard_sizes: dict[str, int] = {}
    shard_bytes = 5_000_000

    for s in range(6):
        shard_name = f"model-{s + 1:05d}-of-00006.safetensors"
        shard_sizes[shard_name] = shard_bytes

    for lidx in range(12):
        primary_shard = f"model-{(lidx // 2) + 1:05d}-of-00006.safetensors"
        weight_map[f"model.layers.{lidx}.self_attn.q_proj.weight"] = primary_shard
        weight_map[f"model.layers.{lidx}.mlp.gate_proj.weight"] = primary_shard
        # Odd layers (except last) spill down_proj into next shard to test 2-shard boundary
        if lidx % 2 == 1 and lidx < 11:
            next_shard = f"model-{(lidx // 2) + 2:05d}-of-00006.safetensors"
            weight_map[f"model.layers.{lidx}.mlp.down_proj.weight"] = next_shard
        else:
            weight_map[f"model.layers.{lidx}.mlp.down_proj.weight"] = primary_shard

    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

    cache_dir = tmp_path / "shard_cache"
    cache_dir.mkdir()

    def pull_fn(shard_name: str) -> pathlib.Path:
        p = cache_dir / shard_name
        p.write_bytes(b"\x00" * 1024)
        return p

    idx = LazyShardIndex.from_index_json(index_path, work_dir=cache_dir)
    # Override tracked logical sizes for exact byte accounting check
    idx.shard_sizes_bytes = dict(shard_sizes)

    visited_layers: list[int] = []
    for lidx, req_shards in idx.stream_layers(
        pull_fn=lambda s: (pull_fn(s), shard_bytes)[1],
    ):
        visited_layers.append(lidx)
        assert len(req_shards) <= 2
        for s in req_shards:
            assert (cache_dir / s).is_file()

    assert visited_layers == list(range(12))
    stats = idx.stats()
    assert stats["peak_active_shards"] <= 2
    assert stats["current_active_shards"] == 0
    assert stats["evicted_shards_count"] == 6
    assert stats["peak_raw_disk_bytes"] <= 2 * shard_bytes
    assert stats["total_pulled_bytes"] == 6 * shard_bytes
    assert stats["total_evicted_bytes"] == 6 * shard_bytes
    # Verify all raw shard files were physically deleted from disk
    assert list(cache_dir.glob("*.safetensors")) == []


# ---------------------------------------------------------------------------
# 3. ActivationRelayBuffer exact bit-for-bit roundtrip (RAM & NVMe mmap)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["ram", "nvme_mmap"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_activation_relay_buffer_exact_roundtrip(
    mode: str,
    dtype: torch.dtype,
    tmp_path: pathlib.Path,
) -> None:
    torch.manual_seed(42)
    shape = (10, 7, 32)
    src = torch.randn(shape, dtype=torch.float32).to(dtype=dtype)

    mmap_path_saved: pathlib.Path | None = None
    with ActivationRelayBuffer(
        shape,
        dtype=dtype,
        mode=mode,
        work_dir=tmp_path,
        name=f"test_{mode}_{dtype}",
    ) as relay:
        mmap_path_saved = relay.mmap_path
        # Write in uneven micro-batches
        relay.write_batch(0, src[0:4])
        relay.write_batch(4, src[4:7])
        relay.write_batch(7, src[7:10])
        relay.flush()

        # Full roundtrip
        recovered = relay.read_all()
        assert recovered.dtype == dtype
        assert recovered.shape == shape
        assert torch.equal(recovered, src)

        # Micro-batch iterator roundtrip
        chunks = []
        for s_idx, e_idx, batch in relay.iter_batches(batch_size=3):
            assert batch.dtype == dtype
            assert torch.equal(batch, src[s_idx:e_idx])
            chunks.append(batch)
        assert torch.equal(torch.cat(chunks, dim=0), src)

    if mode == "nvme_mmap" and mmap_path_saved is not None:
        assert not mmap_path_saved.exists()


# ---------------------------------------------------------------------------
# 4. Numerical equivalence (Delta_max < 1e-6) across N=1, 2, 3 workers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [4, 3])
def test_dense_row_sharded_exact_equivalence_n1_n2_n3(bits: int) -> None:
    torch.manual_seed(123)
    out_features, in_features = 192, 64
    weight = torch.randn(out_features, in_features, dtype=torch.float32) * 0.1
    activations = torch.randn(16, 8, in_features, dtype=torch.float32)

    orch1 = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")],
        vram_weights=[1.0],
        micro_batch_size=4,
        emit_tp=False,
    )
    orch2 = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")] * 2,
        vram_weights=[24.0, 24.0],
        micro_batch_size=4,
        emit_tp=False,
    )
    orch3_het = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")] * 3,
        vram_weights=[24.0, 24.0, 32.0],
        micro_batch_size=4,
        emit_tp=False,
    )

    r1 = orch1.transmute_dense_layer(weight, activations, bits=bits, group_size=32)
    r2 = orch2.transmute_dense_layer(weight, activations, bits=bits, group_size=32)
    r3 = orch3_het.transmute_dense_layer(weight, activations, bits=bits, group_size=32)

    for res in (r2, r3):
        delta_deq = float((r1.dequant_weight - res.dequant_weight).abs().max().item())
        delta_scales = float((r1.scales - res.scales).abs().max().item())
        assert delta_deq < 1e-6, f"Dense dequant mismatch: {delta_deq}"
        assert delta_scales < 1e-6, f"Dense scales mismatch: {delta_scales}"
        assert torch.equal(r1.qweight, res.qweight)

    # Verify heterogeneous row split on 3 workers ([24, 24, 32])
    lens3 = [b - a for a, b in r3.worker_row_ranges]
    assert sum(lens3) == out_features
    assert lens3[2] > lens3[0]


def test_moe_32_experts_exact_equivalence_n1_n2_n3() -> None:
    torch.manual_seed(456)
    num_experts = 32
    hidden = 32
    moe_inter = 48
    activations = torch.randn(8, 8, hidden, dtype=torch.float32)

    experts = [
        {
            "gate_proj": torch.randn(moe_inter, hidden, dtype=torch.float32) * 0.08,
            "up_proj": torch.randn(moe_inter, hidden, dtype=torch.float32) * 0.08,
            "down_proj": torch.randn(hidden, moe_inter, dtype=torch.float32) * 0.08,
        }
        for _ in range(num_experts)
    ]

    orch1 = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")],
        vram_weights=[1.0],
        micro_batch_size=4,
        emit_tp=False,
    )
    orch2 = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")] * 2,
        vram_weights=[24.0, 24.0],
        micro_batch_size=4,
        emit_tp=False,
    )
    orch3 = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")] * 3,
        vram_weights=[24.0, 24.0, 32.0],
        micro_batch_size=4,
        emit_tp=False,
    )

    m1 = orch1.transmute_moe_layer(experts, activations, bits=4, group_size=16)
    m2 = orch2.transmute_moe_layer(experts, activations, bits=4, group_size=16)
    m3 = orch3.transmute_moe_layer(experts, activations, bits=4, group_size=16)

    assert len(m1.experts) == len(m2.experts) == len(m3.experts) == num_experts
    assert sum(b - a for a, b in m3.worker_expert_ranges) == num_experts
    assert (m3.worker_expert_ranges[2][1] - m3.worker_expert_ranges[2][0]) > (
        m3.worker_expert_ranges[0][1] - m3.worker_expert_ranges[0][0]
    )

    for e_idx in range(num_experts):
        for pname in ("gate_proj", "up_proj", "down_proj"):
            ref = m1.experts[e_idx][pname]
            for other_moe in (m2, m3):
                got = other_moe.experts[e_idx][pname]
                delta = float((ref.dequant_weight - got.dequant_weight).abs().max().item())
                assert delta < 1e-6, f"Expert {e_idx}.{pname} delta={delta}"
                assert torch.equal(ref.qweight, got.qweight)


# ---------------------------------------------------------------------------
# 5. Per-worker OOM backoff halves micro_batch_size cleanly
# ---------------------------------------------------------------------------


def test_per_worker_oom_backoff_halves_micro_batch() -> None:
    torch.manual_seed(77)
    w = torch.randn(64, 32, dtype=torch.float32) * 0.1
    x = torch.randn(16, 4, 32, dtype=torch.float32)

    orch_clean = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")] * 2,
        micro_batch_size=8,
        emit_tp=False,
    )
    ref = orch_clean.transmute_dense_layer(w, x, bits=4, group_size=16)

    seen_mbs: list[int] = []

    def simulated_oom_hook(batch_idx: int, mb: int) -> None:
        if batch_idx == 0:
            seen_mbs.append(mb)
        if mb > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    orch_oom = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")] * 2,
        micro_batch_size=8,
        emit_tp=False,
    )
    got = orch_oom.transmute_dense_layer(w, x, bits=4, group_size=16, batch_hook=simulated_oom_hook)

    assert seen_mbs == [8, 4, 2]
    assert orch_oom.oom_backoff_events == 2
    delta = float((ref.dequant_weight - got.dequant_weight).abs().max().item())
    assert delta < 1e-6
    assert torch.equal(ref.qweight, got.qweight)


# ---------------------------------------------------------------------------
# 6. Crash-and-resume bit-for-bit parity (abort after layer 2 of 4 -> resume)
# ---------------------------------------------------------------------------


def _build_synthetic_4layer_model() -> tuple[list[LayerSpec], torch.Tensor, dict[str, str]]:
    torch.manual_seed(999)
    hidden, inter, moe_inter, num_experts = 32, 48, 24, 8
    layers: list[LayerSpec] = []
    weight_map: dict[str, str] = {}

    for lidx in range(4):
        shard = f"model-{(lidx // 2) + 1:05d}-of-00002.safetensors"
        if lidx in (0, 2):
            weight_map[f"model.layers.{lidx}.mlp.gate_proj.weight"] = shard
            weight_map[f"model.layers.{lidx}.mlp.up_proj.weight"] = shard
            weight_map[f"model.layers.{lidx}.mlp.down_proj.weight"] = shard
            layers.append(
                LayerSpec(
                    layer_index=lidx,
                    layer_type="dense",
                    dense_weights={
                        "gate_proj": torch.randn(inter, hidden) * 0.05,
                        "up_proj": torch.randn(inter, hidden) * 0.05,
                        "down_proj": torch.randn(hidden, inter) * 0.05,
                    },
                    bits=4,
                    group_size=16,
                )
            )
        else:
            experts = []
            for e in range(num_experts):
                weight_map[f"model.layers.{lidx}.mlp.experts.{e}.gate_proj.weight"] = shard
                weight_map[f"model.layers.{lidx}.mlp.experts.{e}.up_proj.weight"] = shard
                weight_map[f"model.layers.{lidx}.mlp.experts.{e}.down_proj.weight"] = shard
                experts.append(
                    {
                        "gate_proj": torch.randn(moe_inter, hidden) * 0.05,
                        "up_proj": torch.randn(moe_inter, hidden) * 0.05,
                        "down_proj": torch.randn(hidden, moe_inter) * 0.05,
                    }
                )
            layers.append(
                LayerSpec(
                    layer_index=lidx,
                    layer_type="moe",
                    moe_experts=experts,
                    router_weight=torch.randn(num_experts, hidden) * 0.1,
                    top_k=2,
                    bits=4,
                    group_size=16,
                )
            )

    x0 = torch.randn(8, 6, hidden, dtype=torch.float32)
    return layers, x0, weight_map


def test_crash_and_resume_bit_for_bit_identical(tmp_path: pathlib.Path) -> None:
    layers, x0, weight_map = _build_synthetic_4layer_model()

    # Run A: uninterrupted baseline
    dir_full = tmp_path / "full_run"
    tp_full = io.StringIO()
    orch_full = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")] * 2,
        vram_weights=[24.0, 24.0],
        micro_batch_size=4,
        emit_tp=True,
        tp_stream=tp_full,
    )
    res_full = orch_full.run_layer_pipeline(
        layers,
        x0,
        checkpoint_dir=dir_full,
        relay_mode="nvme_mmap",
        shard_index=LazyShardIndex(weight_map),
    )

    # Check mandatory @@TP linear progress lines
    tp_lines = tp_full.getvalue()
    assert "@@TP hecho=1 total=4 unidad=capas" in tp_lines
    assert "@@TP hecho=4 total=4 unidad=capas" in tp_lines

    # Run B: crash after completing layer 1 (2 of 4 layers done), then resume
    dir_crash = tmp_path / "crash_resume_run"
    orch_part1 = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")] * 2,
        vram_weights=[24.0, 24.0],
        micro_batch_size=4,
        emit_tp=False,
    )
    with pytest.raises(PipelineInterruptedError):
        orch_part1.run_layer_pipeline(
            layers,
            x0,
            checkpoint_dir=dir_crash,
            relay_mode="nvme_mmap",
            shard_index=LazyShardIndex(weight_map),
            stop_after_layer=1,
        )

    state_file = dir_crash / RESUME_STATE_FILENAME
    assert state_file.is_file()
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["completed_layers"] == [0, 1]

    # Resume with brand-new orchestrator instance
    orch_part2 = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cpu")] * 2,
        vram_weights=[24.0, 24.0],
        micro_batch_size=4,
        emit_tp=False,
    )
    res_resumed = orch_part2.run_layer_pipeline(
        layers,
        x0,
        checkpoint_dir=dir_crash,
        relay_mode="nvme_mmap",
        shard_index=LazyShardIndex(weight_map),
    )

    assert res_resumed["completed_layers"] == [0, 1, 2, 3]
    assert torch.equal(res_full["final_activations"], res_resumed["final_activations"])

    for lidx in range(4):
        lf = res_full["layers"][lidx]
        lr = res_resumed["layers"][lidx]
        assert lf["layer_type"] == lr["layer_type"]
        if lf["layer_type"] == "dense":
            for pname in ("gate_proj", "up_proj", "down_proj"):
                assert torch.equal(lf["projections"][pname]["qweight"], lr["projections"][pname]["qweight"])
                assert torch.equal(lf["projections"][pname]["scales"], lr["projections"][pname]["scales"])
                assert torch.equal(
                    lf["projections"][pname]["dequant_weight"],
                    lr["projections"][pname]["dequant_weight"],
                )
        else:
            assert len(lf["experts"]) == len(lr["experts"])
            for e_idx in range(len(lf["experts"])):
                for pname in ("gate_proj", "up_proj", "down_proj"):
                    assert torch.equal(
                        lf["experts"][e_idx][pname]["qweight"],
                        lr["experts"][e_idx][pname]["qweight"],
                    )
                    assert torch.equal(
                        lf["experts"][e_idx][pname]["dequant_weight"],
                        lr["experts"][e_idx][pname]["dequant_weight"],
                    )


# ---------------------------------------------------------------------------
# 7. CLI smoke & dry-run execution test
# ---------------------------------------------------------------------------


def test_cli_planificar_multigpu_dry_run_and_json() -> None:
    script = _REPO_ROOT / "scripts" / "planificar_transmutacion_multigpu.py"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--model",
            "deepseek-250b-moe",
            "--gpus",
            "24,24,24",
            "--dry-run-exec",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "@@TP hecho=4 total=4 unidad=capas" in proc.stdout
    assert "deepseek-250b-moe" in proc.stdout

    proc_json = subprocess.run(
        [
            sys.executable,
            str(script),
            "--model",
            "deepseek-671b-moe",
            "--gpus",
            "24,24,32",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc_json.returncode == 0, proc_json.stderr
    payload = json.loads(proc_json.stdout)
    assert payload["plan"]["model_name"] == "deepseek-671b-moe"
    assert payload["plan"]["num_gpus"] == 3
    assert payload["plan"]["is_heterogeneous"] is True


# ---------------------------------------------------------------------------
# 8. Real Multi-GPU CUDA test (Phase 2 verification on >= 2 CUDA GPUs)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >=2 CUDA GPUs")
def test_real_multi_gpu_cuda0_cuda1_dense_and_moe_equivalence() -> None:
    torch.manual_seed(2026)
    out_features, in_features = 512, 128
    weight = torch.randn(out_features, in_features, dtype=torch.float32) * 0.08
    activations = torch.randn(16, 16, in_features, dtype=torch.float32)

    orch_1gpu = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cuda:0")],
        vram_weights=[1.0],
        micro_batch_size=8,
        emit_tp=False,
    )
    orch_2gpu = MultiGPUTransmuteOrchestrator(
        devices=[torch.device("cuda:0"), torch.device("cuda:1")],
        vram_weights=[1.0, 1.0],
        micro_batch_size=8,
        emit_tp=False,
    )

    # Dense Row-Sharded GPTQ on cuda:0 + cuda:1 vs cuda:0
    d1 = orch_1gpu.transmute_dense_layer(weight, activations, bits=4, group_size=64)
    d2 = orch_2gpu.transmute_dense_layer(weight, activations, bits=4, group_size=64)
    delta_dense = float((d1.dequant_weight - d2.dequant_weight).abs().max().item())
    assert delta_dense < 1e-5, f"CUDA 2-GPU dense mismatch: {delta_dense}"
    assert torch.equal(d1.qweight, d2.qweight)

    # 16-Expert MoE Expert-Parallel GPTQ on cuda:0 + cuda:1 vs cuda:0
    hidden, moe_inter = 64, 96
    x_moe = torch.randn(12, 8, hidden, dtype=torch.float32)
    experts = [
        {
            "gate_proj": torch.randn(moe_inter, hidden, dtype=torch.float32) * 0.08,
            "up_proj": torch.randn(moe_inter, hidden, dtype=torch.float32) * 0.08,
            "down_proj": torch.randn(hidden, moe_inter, dtype=torch.float32) * 0.08,
        }
        for _ in range(16)
    ]
    m1 = orch_1gpu.transmute_moe_layer(experts, x_moe, bits=4, group_size=32)
    m2 = orch_2gpu.transmute_moe_layer(experts, x_moe, bits=4, group_size=32)
    for e_idx in range(16):
        for pname in ("gate_proj", "up_proj", "down_proj"):
            delta_e = float(
                (m1.experts[e_idx][pname].dequant_weight - m2.experts[e_idx][pname].dequant_weight)
                .abs()
                .max()
                .item()
            )
            assert delta_e < 1e-5, f"CUDA 2-GPU expert {e_idx}.{pname} mismatch: {delta_e}"
            assert torch.equal(m1.experts[e_idx][pname].qweight, m2.experts[e_idx][pname].qweight)
