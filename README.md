# soliton-transmute

Production-grade transmutation toolkit that converts **Qwen3.5 / Qwen3.8** hybrid checkpoints (`Qwen3_5ForConditionalGeneration` / `Qwen3_5TextModel`) into **Soliton-Core** checkpoints targeting `vllm-IdiotSavant` and pure PyTorch/safetensors inference.

## Architecture & Operators

1. **Solitonic GDN (`src/soliton_transmute/operators/solitonic_gdn.py`)**:
   - `SO(2)^{d_k/2}` data-dependent gauge rotation (`B_theta=0` exact step-0 identity) with **FP64 `mod 2*pi` chunk-boundary wrapping** (`BT=64`) eliminating FP32 phase ULP drift over 1M+ tokens.
   - **Householder-Cayley** $\beta_t = 2 \sigma(-\operatorname{softplus}(\ln 2 - b_t) + \Delta b_t) \in (0, 2)$ with exact step-0 calibration ($\Delta b_t = 0 \implies \beta_t \equiv \sigma(b_t)$).
   - **Inverse-Free Causal Relative WY BBP Anisotropic Decay** ($r=8$, never computing $D_c^{-t}$) paired with a **Split-Subspace Ginzburg-Landau Filter** acting exclusively on $S_\perp / \max(\sigma_r, \sigma_{\text{bbp}}, \varepsilon) \in [0, 1]$ with $(\gamma, \kappa, \mu) = (0.08, 0.36, 0.28)$ ($f'(\sigma) \ge 0.60 > 0$, $f(1)=1$, anti-zombie guard $\alpha_{\text{chunk}} > 0.30$).
   - **Darboux-Split** ($M=24$ discrete slots, differentiable soft addressing, EMA recency $\rho_u=0.999$, Modern Hopfield readout, $\lambda_{\text{sol}}=0$ step-0 parity).
   - Optional $H_k: H \to H_V$ key-head decoupling ($\Delta=0$ at step 0, 0 extra state bytes), activation-aware SVD of `in_proj_z`, and exact internal Walsh-Hadamard conjugation $\tilde{S} = H_V S H_K^T$.

2. **TransMLA (`src/soliton_transmute/operators/trans_mla.py`)**:
   - Preserves the 25% MRoPE key slice (`K_rope`) **100% untouched** ($\Delta = 0$, PESQ-shielded).
   - Joint Activation-Aware SVD via Cholesky $L_x L_x^T = \Sigma_x + \lambda I$ on stacked $[W_{k,\text{nope}}; W_v] \to (W_{\text{dkv}}, W_{\text{uk}}, W_{\text{uv}})$.
   - Zone I Sliding Window Attention (`window=2048`) tagging ($\Delta = 0$ on weights).

3. **Solitonic MoEfication (`src/soliton_transmute/operators/moefication.py`)**:
   - SwiGLU per-neuron output energy $E_j$ and co-activation $C_{jk}$ profiling.
   - Top `d_shared` neurons preserved 100% intact as `FFN_core`.
   - Balanced co-activation clustering into $E$ micro-experts (`top-k=2`) with CODIRT03-style spherical unit prototypes $p_e$.

4. **Vocabulary Pruning, Readout Residual Adapter & Profile B (`src/soliton_transmute/operators/vocab_and_slice.py`)**:
   - Reduced-rank closed-form least-squares tying $E_{\text{act}}(I + B_{\text{out}} A_{\text{out}}) \approx W_{\text{lm,act}}$.
   - Profile B (`compact`): `SliceGPT` residual width projection ($D \to D'$) and Block Influence ($BI_\ell = 1 - \mathbb{E}[\cos(h_\ell, h_{\ell+1})]$) depth scoring.

5. **Streaming Transmuter, Logit-KL Healing, and vLLM Bridge**:
   - `transmuter.py`: 1-layer-at-a-time streaming conversion on GPU 1 under `sysguard.CandadoGPU(gpu_id=1)`.
   - `healing.py`: Short Logit-KL + hidden-state distillation freezing intact weights and healing only compressed/new adapters.
   - `vllm_bridge.py`: Out-of-tree `SolitonCoreForCausalLM` registration for `vllm-IdiotSavant`.

## Execution (Always via `testspane-run`)

```bash
# Unit tests
testspane-run --nombre "soliton-transmute-unit" --pasos "unit_tests" --tope 600 --silencio 120 -- \
  /home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python \
  /home/usuario/proyectos/soliton-transmute/scripts/run_tests.py

# Pilot 0.8B conversion + healing + vLLM bridge verification (GPU 1 only)
testspane-run --nombre "soliton-piloto-08b" --pasos "inspeccionar,convertir,medir_zeroshot,healing_kl,verificar_vllm" --tope 3600 --silencio 300 -- \
  /home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python \
  /home/usuario/proyectos/soliton-transmute/scripts/run_piloto_08b.py

# 27B 64-layer streaming spectral profiler (GPU 1 only)
testspane-run --nombre "soliton-perfilar-27b" --pasos "inspeccionar,perfilar,resumen" --tope 7200 --silencio 300 -- \
  /home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python \
  /home/usuario/proyectos/soliton-transmute/scripts/perfilar_27b.py
```


---

## Verified Empirical Results (`2026-12-25`, 2× RTX 3090 `sm_86`)

### 1. Live `vllm serve` Standard Benchmarks (`eval_benchmarks_vllm.py`)

| Model | Hardware / Size | MMLU | GPQA Diamond | IFBench (strict / inst) | HLE (`% unclosed`) | NIAH multi-KV (`K32 / K64 / K128`) | Agg tok/s (TTFT) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-0.8B` Base (BF16) | 1× 3090 (`1.51 GB`) | `45.0%` (`36/80`) | `15.0%` (`6/40`) | `43.3% / 41.7%` | `0/20` (`0%`) | `25.0%` | `1,573.5` (`94.5 ms`) |
| **`0.8B idiotsavant-soliton`** (`SolitonCore`, `KL=0.0132`) | 1× 3090 (`1.51 GB`) | `42.5%` (`34/80`) | `12.5%` (`5/40`) | **`46.7% / 50.0%`** | `0/20` (`0%`) | `16.7%` (`K32: 50%`) | **`1,625.5`** (**`52.1 ms`**) |
| **`27B fiber-wired`** (`idiotSavant_sm_86` W4A8 + 5 PTX/Triton kernels) | 2× 3090 TP=2 (`18.60 GB`) | **`73.8%`** (`59/80`) | **`37.5%`** (`15/40`) | **`56.7% / 61.1%`** | `0.0%` (`0/20`, `0%`) | `66.7%` (`75 / 50 / 75%`) | **`367.7`** (**`676 ms`**) |
| **`27B idiotsavant-soliton`** (`SolitonCore` W4A16 `g64` + TransMLA `c_kv=768` BF16 `99.40%` E; fast export w/o QuaRot/full GPTQ) | 2× 3090 TP=2 (`18.25 GB`) | `67.5%` (`54/80`) | `25.0%` (`10/40`) | `53.3% / 55.6%` | **`5.0%`** (`1/20`, `0%`) | **`75.0%`** (**`81.3 / 100 / 93.8%`**) | `326.3` (`1,077 ms`) |
| **`27B soliton_v3_1gpu`** (`W2_E8_SVD32` + `W3_LLOYD` + `W4` + `PESQ W8`; held-out `KL=0.2329`, `top-5=93.99%`) | **1× 3090** (`12.80 GB`, `21.8/24 GiB` w/ KV) | `56.2%` (`9/16` compact) | *(watchdog 360s in eager)* | — | — | — | `~16.4` @ `conc=8` |

- **0.8B Staged `H2-Only` (`SO(2)` continuous phase, `lr=5e-5`, warmup=20):** beats vanilla GDN on **both** language KL (`0.3977` vs `0.4174`) and multi-KV NIAH (`88.9% / NLL 0.181` vs `83.3% / NLL 0.317`, `K=64: 66.7% → 83.3%`).
- **GPU `sm_86` Kernel Panel (`21/21 PASS`) & Solitonic KV Cache Verification (`30/30 PASS` on GPU 1):**
  - Production P0/P1 in `vllm-IdiotSavant` (`wt/qwen3.8-27b-fiber`): `#1 PESQ + #6A SWA` (`9/9 PASS`, `nvcc 13.5 sm_86` `0 B` spills, `41.5×` MRoPE isolation), `#2 PESQ-TransMLA Absorbed + #6B CLA` (`6/6 PASS`, `r_knorm` parity `Δ_max=2.09e-7`, `cos_tiered=0.9988`, `0 B` CLA duplicate VRAM, `2.35 GB` P0 / `1.43 GB` P1 @ 262K).
  - Research P1/P2 in `src/soliton_transmute/kv_soliton/`: `#3 Darboux FP32 LSE + #4 GDN Resonance` (`5/5 PASS`, `2,169×` lower error vs pure eviction, stable at `T=262,144`), `#5 Complex-Phase Elastic Merge + #7 Page-SVD 7A/7B` (`5/5 PASS`, `rel_err=4.29e-16` at `Δt=0`, `0` variable-reassignment corruptions, `7B SNR=35.5 dB`), and `scripts/eval_kv_soliton_falsificacion.py --device cuda` (`5/5 PASS`).

---

## Documentation, Simulators & Tools Index

- **Solitonic KV Cache Master Monograph:** [docs/INVESTIGACION_KV_SOLITONICA_COMPLETA.md](docs/INVESTIGACION_KV_SOLITONICA_COMPLETA.md) ([base analysis](docs/kv_cache_solitonica.md) · [`Gemini Carbon High` audit & code/test blueprints](docs/kv_cache_solitonica_revision_y_codigo.md))
- **Pareto VRAM Theory & Interactive HTML5 Simulator (19 Dec-2026 frontier models + 1-click Live HuggingFace search + 7 Solitonic KV modes):**
  - Theory: [docs/teoria_pareto_vram_soliton.md](docs/teoria_pareto_vram_soliton.md)
  - Interactive UI (1-click live app via GitHub Pages): **[Abrir Simulador Pareto VRAM](https://idiotsavant-labs.github.io/soliton-transmute/simulador_pareto_vram.html)** *(source: [docs/simulador_pareto_vram.html](docs/simulador_pareto_vram.html) · también abre offline vía `file://` o `python3 scripts/servir_simulador.py`)*
- **Apple Silicon (Metal 3/4, MLX & GGUF) Optimization Blueprint:** [docs/apple_metal_optimizacion.md](docs/apple_metal_optimizacion.md)
- **Google Colab Blackwell 6000 (`G4`, 96 GB) 1-Click Notebook + Pinggy Pro SSH & Live Dashboard:**
  - Notebook: [notebooks/colab_blackwell_96gb_pinggy.ipynb](notebooks/colab_blackwell_96gb_pinggy.ipynb)
  - Open in Colab: `https://colab.research.google.com/github/idiotsavant-labs/soliton-transmute/blob/main/notebooks/colab_blackwell_96gb_pinggy.ipynb`
  - Local SSH/rsync connector: [scripts/conectar_blackwell.py](scripts/conectar_blackwell.py)

```bash
# Run Solitonic KV Cache falsification suite (CPU or GPU 1)
CUDA_VISIBLE_DEVICES=1 testspane-run --nombre "kv-falsificacion" --pasos "prueba1_niah_multikv,prueba2_niah_reassign,prueba3_cwe_fwe_rad,prueba4_3d_mrope_pesq,prueba5_page_svd_e8p" --tope 300 -- \
  python3 scripts/eval_kv_soliton_falsificacion.py --device cuda --out outputs/kv_falsificacion_gpu1.json

# Serve interactive Pareto VRAM simulator locally (optional; file:// also works directly)
python3 scripts/servir_simulador.py --port 8765
```
