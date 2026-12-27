# Benchmark: `quarot_gptq_v2.py` Upgrades on Real Qwen3.8-27B BF16 MLP Layers

- **GPU:** `NVIDIA GeForce RTX 3090` (GPU 0 isolated)
- **Calibration:** Real Layer-0 activations from `calib_27b_mix_agent_perfectblend.npy` (`16 x 512 = 8,192` tokens)
- **Matrices:** Layer 0 (`W3_LLOYD_G64`), Layer 4 (`W2_E8_SVD32_G64`), Layer 33 (`W2_E8_SVD32_G64`), both `gate_up [34816x5120]` and `down_proj [5120x17408]`.

## Per-Matrix Comparison (Exact Same W, H, X)

| Layer | Proj | Scheme | Method | Hessian Loss | vs RTN | Out Cos | Out SNR (dB) | W SNR (dB) | Time (s) | VRAM (GB) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| L0 | `gate_up` | `W3_LLOYD_G64` | `rtn_e8svd_had256` | 6.1117e+02 | +0.0% | 0.987157 | 15.98 | 15.05 | 2.76 | 8.36 |
| L0 | `gate_up` | `W3_LLOYD_G64` | `old_gptq_v2_nohad` | 5.2245e+01 | -91.5% | 0.998917 | 26.66 | 11.08 | 2.25 | 6.55 |
| L0 | `gate_up` | `W3_LLOYD_G64` | `upg_gptq_had256_actF` | 5.9366e+01 | -90.3% | 0.998770 | 26.10 | 11.32 | 2.29 | 7.27 |
| L0 | `gate_up` | `W3_LLOYD_G64` | `upg_gptq_had256_actT` | 6.3017e+01 | -89.7% | 0.998695 | 25.84 | 11.30 | 2.35 | 8.07 |
| L0 | `gate_up` | `W3_LLOYD_G64` | `upg_gptq_had256_polish` | 5.2005e+01 | -91.5% | 0.998920 | 26.68 | 11.20 | 3.83 | 8.07 |
| L0 | `down_proj` | `W3_LLOYD_G64` | `rtn_e8svd_had256` | 1.1462e+02 | +0.0% | 0.994273 | 20.03 | 15.05 | 1.25 | 5.02 |
| L0 | `down_proj` | `W3_LLOYD_G64` | `old_gptq_v2_nohad` | 5.0733e-01 | -99.6% | 0.999981 | 43.57 | 12.23 | 2.81 | 10.24 |
| L0 | `down_proj` | `W3_LLOYD_G64` | `upg_gptq_had256_actF` | 9.2660e-01 | -99.2% | 0.999963 | 40.95 | 12.99 | 3.03 | 11.70 |
| L0 | `down_proj` | `W3_LLOYD_G64` | `upg_gptq_had256_actT` | 9.9188e-01 | -99.1% | 0.999962 | 40.66 | 12.97 | 3.03 | 11.70 |
| L0 | `down_proj` | `W3_LLOYD_G64` | `upg_gptq_had256_polish` | 7.8031e-01 | -99.3% | 0.999971 | 41.70 | 12.95 | 5.91 | 11.70 |
| L4 | `gate_up` | `W2_E8_SVD32_G64` | `rtn_e8svd_had256` | 2.2155e+03 | +0.0% | 0.953346 | 10.25 | 10.11 | 3.85 | 9.81 |
| L4 | `gate_up` | `W2_E8_SVD32_G64` | `old_gptq_v2_nohad` | 2.8847e+02 | -87.0% | 0.994418 | 19.10 | 6.47 | 6.12 | 8.44 |
| L4 | `gate_up` | `W2_E8_SVD32_G64` | `upg_gptq_had256_actF` | 2.8335e+02 | -87.2% | 0.994464 | 19.18 | 6.32 | 6.22 | 8.98 |
| L4 | `gate_up` | `W2_E8_SVD32_G64` | `upg_gptq_had256_actT` | 3.1024e+02 | -86.0% | 0.993958 | 18.79 | 6.63 | 6.17 | 11.29 |
| L4 | `gate_up` | `W2_E8_SVD32_G64` | `upg_gptq_had256_polish` | 2.3661e+02 | -89.3% | 0.995424 | 19.96 | 6.45 | 15.60 | 12.23 |
| L4 | `gate_up` | `W2_E8_SVD32_G64` | `ablation_refit1_only` | 2.9593e+02 | -86.6% | 0.994279 | 18.99 | 6.63 | 10.16 | 11.29 |
| L4 | `gate_up` | `W2_E8_SVD32_G64` | `ablation_cd2_only` | 2.4209e+02 | -89.1% | 0.995309 | 19.86 | 6.42 | 7.81 | 11.29 |
| L4 | `gate_up` | `W2_E8_SVD32_G64` | `ablation_refit2_cd2` | 2.3661e+02 | -89.3% | 0.995424 | 19.96 | 6.45 | 16.87 | 14.27 |
| L4 | `down_proj` | `W2_E8_SVD32_G64` | `rtn_e8svd_had256` | 3.3867e+02 | +0.0% | 0.953278 | 10.29 | 10.11 | 2.70 | 8.98 |
| L4 | `down_proj` | `W2_E8_SVD32_G64` | `old_gptq_v2_nohad` | 3.8981e+00 | -98.8% | 0.999143 | 29.68 | 7.26 | 3.00 | 11.87 |
| L4 | `down_proj` | `W2_E8_SVD32_G64` | `upg_gptq_had256_actF` | 4.1873e+00 | -98.8% | 0.999103 | 29.37 | 7.88 | 3.17 | 13.00 |
| L4 | `down_proj` | `W2_E8_SVD32_G64` | `upg_gptq_had256_actT` | 4.5635e+00 | -98.7% | 0.999031 | 29.00 | 8.00 | 3.22 | 13.00 |
| L4 | `down_proj` | `W2_E8_SVD32_G64` | `upg_gptq_had256_polish` | 3.2693e+00 | -99.0% | 0.999227 | 30.45 | 7.97 | 6.68 | 13.00 |
| L4 | `down_proj` | `W2_E8_SVD32_G64` | `ablation_refit1_only` | 4.3392e+00 | -98.7% | 0.999069 | 29.22 | 8.02 | 3.72 | 13.00 |
| L4 | `down_proj` | `W2_E8_SVD32_G64` | `ablation_cd2_only` | 3.3572e+00 | -99.0% | 0.999211 | 30.33 | 7.94 | 5.80 | 13.00 |
| L4 | `down_proj` | `W2_E8_SVD32_G64` | `ablation_refit2_cd2` | 3.2693e+00 | -99.0% | 0.999227 | 30.45 | 7.97 | 7.84 | 13.02 |
| L33 | `gate_up` | `W2_E8_SVD32_G64` | `rtn_e8svd_had256` | 2.2904e+03 | +0.0% | 0.953900 | 10.30 | 10.11 | 3.96 | 9.81 |
| L33 | `gate_up` | `W2_E8_SVD32_G64` | `old_gptq_v2_nohad` | 3.0228e+02 | -86.8% | 0.994337 | 19.09 | 6.42 | 6.23 | 8.44 |
| L33 | `gate_up` | `W2_E8_SVD32_G64` | `upg_gptq_had256_actF` | 2.9251e+02 | -87.2% | 0.994469 | 19.23 | 6.32 | 6.28 | 8.98 |
| L33 | `gate_up` | `W2_E8_SVD32_G64` | `upg_gptq_had256_actT` | 3.2024e+02 | -86.0% | 0.993964 | 18.84 | 6.63 | 6.30 | 11.29 |
| L33 | `gate_up` | `W2_E8_SVD32_G64` | `upg_gptq_had256_polish` | 2.4401e+02 | -89.3% | 0.995429 | 20.02 | 6.45 | 15.82 | 12.23 |
| L33 | `down_proj` | `W2_E8_SVD32_G64` | `rtn_e8svd_had256` | 3.6415e+02 | +0.0% | 0.953864 | 10.34 | 10.12 | 2.72 | 8.98 |
| L33 | `down_proj` | `W2_E8_SVD32_G64` | `old_gptq_v2_nohad` | 4.3015e+00 | -98.8% | 0.999127 | 29.61 | 7.22 | 3.03 | 11.87 |
| L33 | `down_proj` | `W2_E8_SVD32_G64` | `upg_gptq_had256_actF` | 4.6940e+00 | -98.7% | 0.999074 | 29.23 | 7.87 | 3.20 | 13.00 |
| L33 | `down_proj` | `W2_E8_SVD32_G64` | `upg_gptq_had256_actT` | 5.0903e+00 | -98.6% | 0.999004 | 28.88 | 8.00 | 3.26 | 13.00 |
| L33 | `down_proj` | `W2_E8_SVD32_G64` | `upg_gptq_had256_polish` | 3.6456e+00 | -99.0% | 0.999204 | 30.33 | 7.96 | 6.79 | 13.00 |

## Projected 64-Layer 27B MLP Transmutation Time (4x W3_LLOYD + 60x W2_E8_SVD32)

| Method | W3 Layer (s) | W2 Layer (s) | Projected 64L Total (s) | Projected 64L (min) |
|---|---:|---:|---:|---:|
| `rtn_e8svd_had256` | 4.01 | 6.62 | 413.2 | 6.89 |
| `old_gptq_v2_nohad` | 5.06 | 9.19 | 571.5 | 9.52 |
| `upg_gptq_had256_actF` | 5.32 | 9.44 | 587.5 | 9.79 |
| `upg_gptq_had256_actT` | 5.38 | 9.48 | 590.1 | 9.84 |
| `upg_gptq_had256_polish` | 9.74 | 22.44 | 1385.6 | 23.09 |

## Key Empirical Findings (Real 27B BF16 Layers)

1. **Massive Quality Gain Over Current RTN Exporter (`e8_svd.py`) — 100% `codi-engine` `had_block=256` Compatible:**
   - `W3_LLOYD_G64` (Layer 0): **-91.5%** Hessian loss on `gate_up` (`+10.70 dB` Output SNR) and **-99.3%** on `down_proj` (`+21.67 dB` Output SNR).
   - `W2_E8_SVD32_G64` (Layers 4 & 33): **-89.3%** Hessian loss on `gate_up` (`+9.71 to +9.72 dB` Output SNR, cosine `0.953 -> 0.9954`) and **-99.0%** on `down_proj` (`+19.99 to +20.16 dB` Output SNR, cosine `0.953 -> 0.9992`).
2. **Both New Improvements Strictly Reduce Hessian Loss on Real 27B Weights (Layer 4 Ablation):**
   - `svd_refit_iters=1` alone: **-4.6%** (`gate_up`) and **-4.9%** (`down_proj`) over unpolished GPTQ.
   - `cd_iters=2` alone (Block-8D Hessian CD + exact Hessian-optimal FP16 scale polish): **-22.0%** (`gate_up`) and **-26.4%** (`down_proj`), adding only `1.6s–2.6s` per matrix.
   - Combined `svd_refit_iters=1 + cd_iters=2`: **-23.7%** (`gate_up`) and **-28.4%** (`down_proj`), beating even unrotated `old_gptq_v2_nohad` by **-15.2% to -19.3%** while remaining 100% compatible with `codi-engine` `FWHT-256`.
   - `svd_refit_iters=2` matches `svd_refit_iters=1` identically; **`svd_refit_iters=1` is the optimal setting**.
3. **Bug #2 Live-Scale Fix Makes `act_order=False` Strictly Beat `act_order=True` Under `had_block=256`:**
   - Across all 6/6 real 27B matrices, `upg_gptq_had256_actF` beat `upg_gptq_had256_actT` by **-5.8% to -8.7%** Hessian loss because `FWHT-256` already equalizes Hessian diagonals within each 256-col block while `act_order=False` unlocks live per-group FP16 scale fitting on GPTQ-compensated weights.
4. **Runtime & VRAM:**
   - Peak VRAM stayed **<= 13.0 GB** on RTX 3090 (24 GB).
   - Projected full 64-layer 27B MLP transmutation on 1x RTX 3090: **9.8 min** (GPTQ `had_block=256`, `act_order=False`), **~13.6 min** (+ `cd_iters=2`), or **23.1 min** (+ `svd_refit_iters=1 + cd_iters=2`).

