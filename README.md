<div align="center">

<img src="docs/assets/soliton-hero-banner.png" alt="soliton-transmute — Spectral Physics for Production LLM Inference" width="100%" />

<br />

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![CUDA sm_86 / sm_120](https://img.shields.io/badge/CUDA-sm__86%20%7C%20sm__120%20%C2%B7%200%20B%20Spills-76B900?style=flat-square&logo=nvidia&logoColor=white)](docs/INVESTIGACION_KV_SOLITONICA_COMPLETA.md)
[![Apple Metal 3.1 / MLX](https://img.shields.io/badge/Apple%20Silicon-Metal%203.1%20%2F%20MLX-000000?style=flat-square&logo=apple&logoColor=white)](docs/apple_metal_optimizacion.md)
[![codi-engine C++20](https://img.shields.io/badge/codi--engine-C%2B%2B20%20%2F%20PTX-00599C?style=flat-square&logo=cplusplus&logoColor=white)](docs/INVESTIGACION_KV_SOLITONICA_COMPLETA.md)
[![Pareto Simulator](https://img.shields.io/badge/Live%20App-Pareto%20VRAM%20Simulator-38BDF8?style=flat-square)](https://idiotsavant-labs.github.io/soliton-transmute/simulador_pareto_vram.html)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/idiotsavant-labs/soliton-transmute/blob/main/notebooks/colab_blackwell_96gb_pinggy.ipynb)

### Spectral Physics, Solitonic KV Caches & Multi-GPU Out-of-Core Transmutation for Frontier LLMs (`0.8B → 671B`)

[**Launch Interactive Pareto VRAM Simulator ↗**](https://idiotsavant-labs.github.io/soliton-transmute/simulador_pareto_vram.html) · [**Blackwell 96 GB Colab ↗**](https://colab.research.google.com/github/idiotsavant-labs/soliton-transmute/blob/main/notebooks/colab_blackwell_96gb_pinggy.ipynb) · [**Solitonic KV Monograph**](docs/INVESTIGACION_KV_SOLITONICA_COMPLETA.md) · [**Multi-GPU 250B+ Architecture**](docs/arquitectura_transmutador_multigpu_250b.md) · [**`.solpak` On-Disk Codec**](docs/compresion_disco_solitonica.md)

</div>

---

## At a Glance — Verified Engineering Metrics

| Frontier Capability | Verified Metric | Hardware / Proof |
| :--- | :--- | :--- |
| **27B on 1× Consumer GPU (`soliton_v3`)** | **`12.80 GB` VRAM** · **`10.18×`** `W3_LLOYD` / **`8.65×`** `W2_E8_SVD32` CUDA speedup | 1× RTX 3090 `sm_86` · **57/57 kernels `0 B` spills** · `torch.cuda.CUDAGraph()` 10× replay `PASS` |
| **Solitonic KV Cache (`#1–#6B` Production)** | **`3.34×` (`5.15 GB`)** → **`7.31×` (`2.35 GB`)** → **`12.04×` (`1.43 GB` @ 262K)** | Qwen3.8-27B (`17.18 GB` BF16 baseline) · `41.5×` MRoPE phase isolation · `0 B` CLA follower VRAM |
| **Solitonic KV Cache (`#3+#4+#5` Research)** | **`O(1)` (`49–122 MB` @ 262K, `196×–350×`)** · **`100.0%`** RULER/NIAH vs `0–53%` eviction | **4/4 Triton `sm_86` kernels `0 B` spills** · `6/6` CUDA falsification `PASS` · `sk30` virtual group `g30+1` |
| **Multi-GPU `N`-Card Out-of-Core (`250B–671B`)** | **`7.58 GB/GPU`** (`DeepSeek-250B`) · **`10.73 GB/GPU`** (`DeepSeek-671B`) | **2× RTX 3090 (`cuda:0+1`) `40/40 PASS`** · Pull-Transmute-Evict saves **`483.9 GB–1.32 TB`** disk |
| **Solitonic On-Disk Compression (`.solpak` v1)** | **`1.340 bpw`** bit-exact lossless E8P (`-33%` vs raw) · **27B `7.35–9.16 GB`** · **250B `41–49 GB`** | `18/18 PASS` · Zero-Sign Elision + K-way rANS + Log2-Delta Scales (`2.96×`) + MoE Centroid-Delta (`-45.6%`) |
| **Apple Silicon Metal 3.1 / MLX** | **`1.37e-12 rad`** drift @ 1M tokens (`1.5×10¹²×` vs FP32) · **`12.87 GB`** compact 27B | Pure FP32 Dekker `float2` `SO(2)` · `0` `double` types in MSL 3.1 · `19/19 PASS` |

---

## Architecture — From Spectral Physics to 3 Native Runtimes

<div align="center">
<img src="docs/assets/soliton-architecture-pipeline.png" alt="soliton-transmute Architecture Pipeline: 250B BF16 -> Soliton Core -> CUDA / Metal / C++" width="100%" />
</div>

`soliton-transmute` converts dense and hybrid attention/recurrent checkpoints (`Qwen3.5/3.8`, `DeepSeek-V3/V4`, `GLM-5`, `Mistral-Large-3`, `Qwen4`) into **Soliton-Core** representations by separating **coherent bound states** (high-energy spectral modes, `MRoPE` positional phase, attention sinks, SVD rank-32 residuals) from **dispersive radiation** (redundant background weight/KV energy).

```mermaid
flowchart LR
    HF["HuggingFace BF16 / FP8\n(0.8B → 27B → 250B–671B)"] --> MGPU["Multi-GPU Out-of-Core Streamer\nO(1 layer) VRAM · Pull-Transmute-Evict"]
    MGPU --> OP1["QuaRot Hadamard + Hessian GPTQ v2\nW4 / W3_LLOYD / W2_E8_SVD32"]
    MGPU --> OP2["Solitonic GDN Operators\nSO(2) FP64 · Cayley beta · Ginzburg-Landau"]
    MGPU --> OP3["TransMLA + PESQ KV Folding\nK_rope INT8 + c_kv Tiered + r_knorm"]
    OP1 & OP2 & OP3 --> DISK[".solpak v1 On-Disk Codec\nZero-Sign E8P + rANS + MoE Centroid-Delta"]
    OP1 & OP2 & OP3 --> VLLM["vllm-IdiotSavant V1\nCUDA sm_86/120 · CUDAGraph · 0 B Spills"]
    OP1 & OP2 & OP3 --> CODI["codi-engine (C++20)\nCUDA PTX / Metal / CPU · .bacodi + Tool Tree"]
    OP1 & OP2 & OP3 --> MLX["Apple Silicon Metal 3.1 / MLX\nDekker float2 SO(2) · UMA Affine uint32"]
```

### Core Solitonic Operators
1. **Solitonic Gated DeltaNet (`src/soliton_transmute/operators/solitonic_gdn.py`)**:
   - **Continuous `SO(2)^{d_k/2}` gauge phase** with FP64 `mod 2π` wrapping (and Dekker `float2` emulation on FP64-free Metal) — eliminates phase drift over 1M+ tokens with exact `B_theta = 0` step-0 identity.
   - **Householder-Cayley** $\beta_t = 2\sigma(-\operatorname{softplus}(\ln 2 - b_t) + \Delta b_t) \in (0, 2)$ with exact step-0 parity ($\Delta b_t = 0 \implies \beta_t \equiv \sigma(b_t)$).
   - **Split-Subspace Ginzburg-Landau spectral filter** $(\gamma, \kappa, \mu) = (0.08, 0.36, 0.28)$ attenuating low-energy noise radiation while preserving bound-state singular values ($\alpha_{\text{chunk}} > 0.30$ anti-zombie guard).
2. **High-Fidelity QuaRot + Hessian GPTQ v2 & Offline Top-K Logit Cache (`quant_v3/quarot_gptq_v2.py`, `offline_logit_cache.py`)**:
   - Exact orthogonal `Q_res` folding (`Δ < 1e-5`, **`7.83×`** outlier peak reduction, kurtosis `270.4 → 1.31`).
   - True Cholesky Hessian GPTQ with `act_order` & adaptive damping (**`-96.7%`** MSE on `W4_SYM_G64` and **`-96.1%`** on `W3_LLOYD_G64` vs naive RTN on correlated outlier activations).
   - Compact disk-backed **Top-64 Teacher Logit Cache** (`386 B/token`, `< 400 MB` per 1M tokens, KL error `1.07e-4` vs exact full-vocab KL) enabling 2-pass `Pass-2 Heal` (`H2 SO(2)` + `#6B CLA`) on 2× 24 GB GPUs without holding teacher + student simultaneously in VRAM.

---

## Solitonic KV Cache (`#1–#7`): Production `12.04×` to Research `O(1)`

<div align="center">
<img src="docs/assets/soliton-kv-physics.png" alt="Solitonic KV Cache — Phase-Envelope Split Quantization & Darboux Condensation" width="100%" />
</div>

Standard BF16 KV caches spend the same 16 bits on fragile **positional phase (`25% MRoPE`)** and redundant **semantic envelope (`75% NoPE + V`)**. Our audited 7-system architecture splits them orthogonally (anchored on `Qwen3.8-27B`: `17.18 GB` BF16 @ 262K, `68.72 GB` @ 1M):

| Tier | System | Mechanism | KV @ 262K (27B) | Compression | Verified Status |
| :---: | :--- | :--- | ---: | ---: | :--- |
| **P0** | **#1 `PESQ`** (`VLLM_IS_KV_PESQ=1`) | Block-diagonal $I_4 \otimes H_{64}$ isolating `K_rope` INT8 from `K_nope/V_T` INT4 `g64` (`77,824 B/pág`, `BS=64`, `VENT=2` mirror) | **`5.15 GB`** | **`3.34×`** | **17/17 GPU 1 `PASS`** · `0 B` spills · `41.5×` MRoPE isolation |
| **P0** | **#2 `PESQ-TransMLA` + #6A `SWA`** | Absorbed `c_kv=768` (`99.40%` E) + exact `r_knorm` (`8 B/tok`, `Δ=2.09e-7`) + Spectral-Tiered (`cos=0.9988`) + Zone I `SWA W=4096` | **`2.35 GB`** | **`7.31×`** | **12/12 GPU 1 `PASS`** · `CUDAGraph` replay verified |
| **P1** | **#6B `CLA` Zero-Duplication** | Zone II follower stations (`L19←L15 … L51←L47`) share leader's physical `PagedLatentCache` pointer (`0 B` extra VRAM) | **`1.43 GB`** (`5.68 GB` @ 1M) | **`12.04×`** | **12/12 GPU 1 `PASS`** · `0 B` duplicate VRAM |
| **P2** | **#3 `Darboux` + #4 `WY Resonance` + #5 `Elastic`** | Bounded $\mathcal{W} \oplus \mathcal{B} \oplus M_{\mathrm{rad}}$ FP32 auto-rescaled bath + WY zero-loop resonance (`48→4`) + FP64 pre-RoPE quadruple-guard merge + `sk30` virtual group `g30+1` | **`49–122 MB`** | **`196×–350×`** (`O(1)`) | **9/9 Triton GPU 1 `PASS`** (`0 B` spills) · **6/6 RULER/NIAH `100%`** vs `0–53%` eviction |

---

## Multi-GPU `N`-Card Out-of-Core Transmutation (`250B–671B` on `2–3×` Consumer GPUs)

Nobody has `500 GB–1.34 TB` of VRAM (or `1.6 TB` free NVMe) to process frontier models in one shot. Our distributed streaming engine (`src/soliton_transmute/distributed/`) reduces peak VRAM to **`O(1 layer)`** using **Zero-Communication Row-Sharded Dense GPTQ**, **VRAM-Weighted Expert-Parallel MoE Distribution**, **Pinned-RAM/NVMe Activation Relay**, and **Lazy Pull → Transmute → Evict** shard refcounting (verified **40/40 `PASS` on live 2× RTX 3090 `cuda:0 + cuda:1`**):

| Frontier Model | Raw BF16 | Topology (`N` GPUs) | Peak VRAM / GPU | Peak Disk (Pull-Evict vs Raw) | Est. Wall Time |
| :--- | ---: | :--- | ---: | ---: | ---: |
| **`DeepSeek-250B MoE`** (`256e`) | `498.6 GB` | `2× RTX 3090 (24 GB)` | **`7.58 GB/GPU`** | **`118.1 GB`** *(saves `483.9 GB`)* | `6.28 h` (`1.95×`) |
| **`DeepSeek-250B MoE`** (`256e`) | `498.6 GB` | `3× RTX 3090 (24 GB)` | **`7.58 GB/GPU`** | **`118.1 GB`** *(saves `483.9 GB`)* | `4.30 h` (`2.85×`) |
| **`DeepSeek-671B MoE`** (`256e`) | `1,342.1 GB` | `2× RTX 3090 (24 GB)` | **`10.73 GB/GPU`** | **`298.6 GB`** *(saves `1.32 TB`)* | `16.95 h` |
| **`DeepSeek-671B MoE`** (`256e`) | `1,342.1 GB` | `3× RTX 3090 (24 GB)` | **`10.73 GB/GPU`** | **`298.6 GB`** *(saves `1.32 TB`)* | `11.61 h` |
| **`Dense-250B`** | `498.3 GB` | `2× RTX 3090 (24 GB)` | **`10.65 GB/GPU`** | **`121.8 GB`** *(saves `483.5 GB`)* | `5.70 h` |

---

## Solitonic On-Disk Compression (`.solpak` v1)

Fixed-width VRAM layouts leave massive entropy on the table on disk. `src/soliton_transmute/disk_codec/` exploits **Zero-Sign Elision on E8P lattices**, **K-way interleaved rANS**, **Sign/Magnitude Bit-Plane Separation**, **Log2-Delta Group Scales**, **Per-Rank Fiber SVD Packing**, and **MoE Spectral Centroid-Delta** (`18/18 PASS`):

| Tensor Section | Eff. `bpw` (`.solpak`) | vs Raw Packed | vs Generic `zlib` | Fidelity |
| :--- | ---: | ---: | ---: | :--- |
| **`W2_E8` (ECVQ Lossless)** | **`1.340 bpw`** | **`-33.0%`** | **`-19.2%`** | **`EXACT (Δ = 0)`** |
| **`W3_LLOYD` (Lossless)** | **`2.838 bpw`** | **`-5.4%`** | **`-4.0%`** | **`EXACT (Δ = 0)`** |
| **`W4_SYM_G64` (Lossless)** | **`3.505 bpw`** | **`-12.4%`** | **`-1.0%`** | **`EXACT (Δ = 0)`** *(floor `3.503`)* |
| **Group Scales FP16 (`log2-delta`)** | **`5.406 bpw`** | **`-66.2%` (`2.96×`)** | **`-59.0%`** | `max_err = 0.97%`, `rms = 0.54%` |
| **Bound-State `SVD_32` (`INT8/6 + fiber`)** | **`6.370 bpw`** | **`-60.2%` (`2.51×`)** | **`-57.0%`** | `cos = 0.999930` |
| **Vocab / `lm_head` (Zipf W8/W4/W3)** | **`3.402 bpw`** | **`-57.8%` (`2.37×`)** | **`-54.9%`** | Top-6.6% W8 / Mid W4 / Tail W3 |
| **MoE `32e` (`Centroid + Delta`)** | **`2.314 bpw`** | **`-45.6%`** | **`-39.1%`** | `cos = 0.99421` (`-35.7%` vs indep.) |

> **Resulting On-Disk Footprint:** **`Qwen3.8-27B`** (`53.79 GB` BF16 → `12.80 GB` VRAM) compresses to **`9.5–10.78 GB` (100% lossless)** or **`7.35–9.16 GB` (near-lossless)**; **`DeepSeek-250B MoE`** (`498.6 GB` BF16) drops to **`41.0–49.3 GB`** (**`10.1×–12.2×`** smaller than BF16).

---

## Interactive Pareto VRAM Simulator (`Modo Base` / `Modo Avanzado`)

Open directly in your browser — **no installation required**:

👉 **[https://idiotsavant-labs.github.io/soliton-transmute/simulador_pareto_vram.html](https://idiotsavant-labs.github.io/soliton-transmute/simulador_pareto_vram.html)**

- **`Modo Base`:** Drag the **Target RAM/VRAM Slider (`4 GB → 512 GB`)** and watch the real-time **`Soliton Auto-Solver` (`~0.3 ms/frame`)** dynamically reconfigure every section (`Zona 1/2/3`, `TransMLA c_kv`, `SVD r`, `KV Mode`) inside the live **Estado del Modelo** blueprint & Pareto chart (`456/456` sweep points verified `0 NaN`, `100%` monotonic KL).
- **`Modo Avanzado`:** Full granular control over every quantization/KV/hardware knob, **19 Dec-2026 frontier models**, and **1-click Live HuggingFace Search**.

---

## Verified Empirical Benchmarks (`2× RTX 3090 sm_86`)

### 1. Live `vllm serve` Standard Benchmarks (`eval_benchmarks_vllm.py`)

| Model | Hardware / Size | MMLU | GPQA Diamond | IFBench (strict / inst) | HLE (`% unclosed`) | NIAH Multi-KV (`K32 / K64 / K128`) | Agg tok/s (TTFT) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-0.8B` Base (BF16) | 1× 3090 (`1.51 GB`) | `45.0%` | `15.0%` | `43.3% / 41.7%` | `0/20` (`0%`) | `25.0%` | `1,573.5` (`94.5 ms`) |
| **`0.8B idiotsavant-soliton`** (`KL=0.0132`) | 1× 3090 (`1.51 GB`) | `42.5%` | `12.5%` | **`46.7% / 50.0%`** | `0/20` (`0%`) | `16.7%` (`K32: 50%`) | **`1,625.5`** (**`52.1 ms`**) |
| **`27B fiber-wired`** (W4A8 + 5 PTX kernels) | 2× 3090 TP=2 (`18.60 GB`) | **`73.8%`** | **`37.5%`** | **`56.7% / 61.1%`** | `0/20` (`0%`) | `66.7%` (`75 / 50 / 75%`) | **`367.7`** (**`676 ms`**) |
| **`27B idiotsavant-soliton`** (fast RTN + TransMLA `c_kv=768`) | 2× 3090 TP=2 (`18.25 GB`) | `67.5%` | `25.0%` | `53.3% / 55.6%` | **`5.0%`** (`1/20`) | **`75.0%`** (**`81.3 / 100 / 93.8%`**) | `326.3` (`1,077 ms`) |
| **`27B soliton_v3_1gpu`** (`KL=0.2329`, `top-5=93.99%`) | **1× 3090** (`12.80 GB`) | `56.2%` *(eager)* | — | — | — | — | Fused CUDA **`10.18×`** faster |

- **0.8B Staged `H2-Only` (`SO(2)` continuous phase):** beats vanilla GDN on **both** language KL (`0.3977` vs `0.4174`) and multi-KV NIAH (`88.9% / NLL 0.181` vs `83.3% / NLL 0.317`, `K=64: 66.7% → 83.3%`).
- **Fused `sm_86` `soliton_v3_gemv.cu` Microbenchmark (`17408×5120`, RTX 3090, `0 B` spills, `CUDAGraph` 10× replay `PASS`):**
  - `W3_LLOYD_G64 M=4`: **`166.9 us`** vs `1,698.8 us` eager (**`10.18×`**)
  - `W4_SYM_G64 M=4`: **`161.8 us`** vs `1,556.5 us` eager (**`9.62×`**)
  - `W2_E8_SVD32_G64 M=4`: **`206.8 us`** vs `1,790.0 us` eager (**`8.65×`**) · `M=1`: **`110.6 us`** (**`3.29×`**)

### 2. Unified GPU Verification Scoreboard (`soliton-fleet8-gpu-verify` — **`134/134 PASS`**, `53.2 s`)
- **`vllm-IdiotSavant` (`wt/qwen3.8-27b-fiber`):** `vllm_pesq_v1` `17/17` · `vllm_transmla_v1` `12/12` (incl. `CUDAGraph`) · `vllm_soliton_v3_cg` `13/13` (**57/57 kernels `0 B` spills**).
- **`soliton-transmute`:** `QuaRot/GPTQ v2 + Apple MLX` `36/36` · `Triton KV #3/#4/#5` `9/9` (`0 B` spills) + `RULER/NIAH CUDA` `6/6` · `Multi-GPU 250B+ (2× RTX 3090)` `40/40` · `Pareto Simulator JS` `4/4` · `.solpak Disk Codec` `18/18`.
- **`codi-engine` (`feat/soliton-engine`):** `ctest` `2/2` · `CUDA/Python parity` `5/5` (**`0 B` spills across `sm_75/80/86/89`**).

---

## Quickstart

```bash
# 1. Plan & dry-run Multi-GPU out-of-core transmutation for DeepSeek-250B on 2x/3x 3090
python3 scripts/planificar_transmutacion_multigpu.py --model deepseek-250b-moe --gpus 24,24,24 --dry-run-exec

# 2. Run Solitonic On-Disk (.solpak v1) compression benchmark across all sections
python3 scripts/bench_disk_soliton_codec.py --quick

# 3. Run High-Fidelity QuaRot + Hessian GPTQ v2 synthetic dry-run
python3 scripts/exportar_27b_v2_quarot_gptq.py --dry-run-synthetic

# 4. Run full RULER / NIAH Solitonic KV Cache falsification suite on GPU 1
CUDA_VISIBLE_DEVICES=1 python3 scripts/eval_kv_ruler_niah_suite.py --device cuda --gpu 1 --quick

# 5. Serve the Pareto VRAM Simulator locally (or open the GitHub Pages live link above)
python3 scripts/servir_simulador.py --port 8765
```

### Transmute for `codi-engine`

One command per model. The output is a new folder with everything `codi-engine` loads with no online conversion, and what the Studio needs to train packs: `.bacodi`, `.atnw8` (Super-KV, `c_kv=768`), `.vit` (vision), `.mtp`, `.dflash2`, `.meta.json` and the paired 16-bit HF model.

```bash
PY=<python with torch, transformers and safetensors; the 4b profile also needs accelerate>
$PY scripts/transmutar.py --perfil 4b       --modelo <HF Qwen/Qwen3.5-4B> --salida <new folder>
$PY scripts/transmutar.py --perfil 27b-11gb --modelo <27B BF16 model>    --salida <new folder>
$PY scripts/transmutar.py --perfil 27b-18gb --modelo <27B BF16 model>    --salida <new folder> --placas 0,1
```

| Profile | Weights | MTP | DFlash2 |
| --- | --- | --- | --- |
| `4b` | official Qwen3.5-4B (checked by SHA-256), full vocabulary, W4 with Hessian, 8-bit head, Super-KV recovery | yes | only if a trained draft is given |
| `27b-11gb` | W2 E8 / W3 Lloyd MLP, W4 attention and head, each matrix quantized once with its Hessian | no | yes |
| `27b-18gb` | W4 with Hessian; 8 bits for head, embeddings, attention input and sensitive layers. What is left of the budget goes to the matrices with the most measured KL per byte | no | yes |

- `--ver-opciones` lists the options of a profile and `--opcion name=value` changes one (for example `--opcion mtp=true`). From Python: `soliton_transmute.perfiles.transmutar(perfil, modelo, salida, placas, opciones, progreso)`.
- `calibracion` sets the texts the Hessians come from: JSONL files in `4b` (empty = the Super-KV recovery texts in `datos`), a `.npy` of token ids `[samples, length]` in the 27B profiles. With `mezcla='{"calls": 1, "prose": 2}'` every profile takes JSONL files and gives each type its share; the type is the `tipo` field of the line or, without it, the file name. Short texts count too: `4b` uses them whole, and the 27B profiles join texts of the same type to fill each sample.
- `cuantizador=signed` rounds the 4-bit weights with less error in the same file format (the scale of a group can be negative, and the integers are polished at the end). It needs a `codi-engine` that has it in `codi_dev.quant.W4_QUANTIZERS`. The default is `max`.
- Only in `4b`: `secuencia=true` quantizes layer by layer, with the inputs the already quantized layers really give, and corrects each matrix for the error it receives; the attention input, which holds Super-KV, is not corrected. `base_superkv=<folder>` reuses the Super-KV recovery of another run instead of repeating it: it must come from the same model (every other tensor is compared) and takes no extra disk.
- An interrupted 27B run continues with the same command. An existing folder from another run is never touched.
- `27b-18gb` takes one or two GPUs: with two, one calibrates while the other quantizes. `4b` and `27b-11gb` use one.
- The run fails if the result has a tensor the engine would not read as is, or if a file is missing.
- `4b` and `27b-18gb` have a rotated residual stream, so their `.vit`, `.mtp` and `.dflash2` only work with their own `.bacodi`. The DFlash2 export needs a `codi-engine` whose `tools/export_dflash2.py` takes `--bacodi` (`SOLITON_EXPORT_DFLASH2` points to another copy).
- Training the 4B DFlash2 draft is a separate step, done in `codi-engine` with `tools/train/trainer_dflash2.py` against the new `.bacodi`. To add it: `scripts/transmutar.py --perfil 4b --salida <folder> --solo-dflash2 <draft folder>`.
- Compare a model with its 16-bit source, in the real engine and always on the same texts: `python -m soliton_transmute.perfiles.medir --bacodi <file> --modelo <HF> --salida outputs/<name>.json`.

---

<details>
<summary><strong>📚 Full Documentation & Repository Index (click to expand)</strong></summary>

### Technical Monographs & Guides
- **Solitonic KV Cache Master Monograph:** [docs/INVESTIGACION_KV_SOLITONICA_COMPLETA.md](docs/INVESTIGACION_KV_SOLITONICA_COMPLETA.md) ([base analysis](docs/kv_cache_solitonica.md) · [`Gemini Carbon High` audit & blueprints](docs/kv_cache_solitonica_revision_y_codigo.md))
- **Multi-GPU `N`-Card Out-of-Core Transmuter (`250B–671B`):** [docs/arquitectura_transmutador_multigpu_250b.md](docs/arquitectura_transmutador_multigpu_250b.md)
- **Solitonic On-Disk Compression (`.solpak` v1):** [docs/compresion_disco_solitonica.md](docs/compresion_disco_solitonica.md)
- **Pareto VRAM Theory & Live Interactive UI:** [docs/teoria_pareto_vram_soliton.md](docs/teoria_pareto_vram_soliton.md) · [Live Simulator ↗](https://idiotsavant-labs.github.io/soliton-transmute/simulador_pareto_vram.html) · [docs/simulador_pareto_vram.html](docs/simulador_pareto_vram.html)
- **Apple Silicon Metal 3.1 / MLX Optimization Blueprint:** [docs/apple_metal_optimizacion.md](docs/apple_metal_optimizacion.md)
- **Google Colab Blackwell 6000 (`G4`, 96 GB) 1-Click Notebook (Pinggy Pro + Backup Failover + Drive/HF):**
  - [notebooks/colab_blackwell_96gb_pinggy.ipynb](notebooks/colab_blackwell_96gb_pinggy.ipynb) · [scripts/conectar_blackwell.py](scripts/conectar_blackwell.py) · [scripts/hf_sync_blackwell.py](scripts/hf_sync_blackwell.py)

### Core Package Map (`src/soliton_transmute/`)
- `operators/` — `solitonic_gdn.py`, `trans_mla.py`, `moefication.py`, `vocab_and_slice.py`
- `quant_v3/` — `e8_svd.py`, `ra_gptq.py`, `calib_v3.py`, `exporter_v3.py`, `quarot_gptq_v2.py`
- `kv_soliton/` — `darboux_condenser.py`, `gdn_resonance.py`, `elastic_merge.py`, `page_e8_svd.py`, `triton_soliton_kv.py`, `sk30_virtual_group.py`
- `distributed/` — `planner.py`, `shard_streamer.py`, `multi_gpu_orchestrator.py`
- `disk_codec/` — `soliton_entropy.py` (`.solpak` v1, E8P Zero-Sign Elision, K-way rANS, MoE Centroid-Delta)
- `mlx_backend/` — `dekker_phase.py`, `hybrid_cache.py`, `exporter_mlx.py`, `metal_kernels/{gdnet_soliton_dekker_fp64,pesq_transmla_decode}.metal`
- `offline_logit_cache.py`, `transmuter.py`, `healing.py`, `vllm_bridge.py`, `sysguard.py`

</details>
