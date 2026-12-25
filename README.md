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
