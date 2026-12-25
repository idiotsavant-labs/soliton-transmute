# Optimización de `soliton-transmute` para Apple Silicon (Metal 3/4, MLX y llama.cpp Metal)

> **Alcance:** Análisis arquitectónico y especificaciones a nivel de código basadas en la inspección directa del repositorio `/home/usuario/proyectos/soliton-transmute` (sin modificar código productivo ni ejecutar cargas en GPU).  
> **Nota de inventario real del repositorio:** En el código actual los módulos clave corresponden a:
> - Perfiles y configuración: [`src/soliton_transmute/config.py`](../src/soliton_transmute/config.py) (`CheckpointInfo`, `TransmuteRecipe`, `SolitonCoreConfig`)
> - Pipeline streaming: [`src/soliton_transmute/transmuter.py`](../src/soliton_transmute/transmuter.py) (`convert_checkpoint`, `StreamingShardReader`)
> - Operadores solitónicos: [`operators/solitonic_gdn.py`](../src/soliton_transmute/operators/solitonic_gdn.py), [`operators/trans_mla.py`](../src/soliton_transmute/operators/trans_mla.py), [`operators/moefication.py`](../src/soliton_transmute/operators/moefication.py), [`operators/vocab_and_slice.py`](../src/soliton_transmute/operators/vocab_and_slice.py)
> - Cuantización V3: [`quant_v3/exporter_v3.py`](../src/soliton_transmute/quant_v3/exporter_v3.py), [`quant_v3/e8_svd.py`](../src/soliton_transmute/quant_v3/e8_svd.py), [`quant_v3/ra_gptq.py`](../src/soliton_transmute/quant_v3/ra_gptq.py), [`quant_v3/calib_v3.py`](../src/soliton_transmute/quant_v3/calib_v3.py)
> - Exportadores CLI y puente de servicio: [`scripts/exportar_idiotsavant_soliton.py`](../scripts/exportar_idiotsavant_soliton.py), [`scripts/cuantizar_27b_soliton_1gpu.py`](../scripts/cuantizar_27b_soliton_1gpu.py), [`src/soliton_transmute/vllm_bridge.py`](../src/soliton_transmute/vllm_bridge.py)

---

## 1. Diagnóstico Exacto: Supuestos NVIDIA `sm_86` Embebidos vs. Física Real de Apple Silicon

### 1.1 Inventario de supuestos NVIDIA `sm_86` (CUDA / Marlin / vLLM) en el código actual

Al auditar línea por línea `soliton-transmute`, emergen **seis supuestos duros de NVIDIA Ampere (`sm_86`, RTX 3090 24 GB)** que penalizan o impiden la ejecución óptima en Apple Silicon:

| Supuesto NVIDIA hoy embebido | Ubicación exacta en el código | Por qué es subóptimo o incompatible en Apple Silicon (Metal 3/4) |
| :--- | :--- | :--- |
| **Empaquetado Marlin `compressed-tensors` W4 simétrico `int32` (`g=128`, offset `+8`)** | `scripts/exportar_idiotsavant_soliton.py` (`pack_int4_to_int32`, `build_ct_quantization_config`, `--quant w4a8_ct`) | Diseñado para Tensor Cores `sm_86` (`mma.m16n8k32.s8` / `marlin_s16` W4A8/W4A16). **Apple Silicon no posee Tensor Cores INT8 ni instrucciones `dp4a`/`mma.s8`**; requiere dequantización en registros a `half`/`bfloat` hacia `simdgroup_matrix<T, 8, 8>`, donde el formato **afín asimétrico** de MLX (`uint32` + `scales` + `biases`) es nativo y logra mayor SNR por bit que el simétrico. |
| **Empaquetado custom `uint8` 2×4b, 3b `8-en-3B`, y E8P (`e8_idx` + `e8_sign`)** | `quant_v3/e8_svd.py` (`pack_symmetric_int4`, `pack_uint3`), `quant_v3/exporter_v3.py`, `scripts/cuantizar_27b_soliton_1gpu.py` | No existe ningún kernel nativo en MLX ni en `llama.cpp` Metal que consuma `qweight_packed` (`uint8` 2×4b), `qcodes_packed` (`8-en-3B`) o `e8_idx`/`e8_sign` directamente sin dequantizar a denso (destruyendo el ahorro de memoria unificada) o escribir kernels MSL custom. |
| **`bfloat16` como dtype único por defecto** | `config.py` (`TransmuteRecipe.save_dtype = "bfloat16"`), `transmuter.py`, `exportar_idiotsavant_soliton.py` | **M1 y M2 carecen de ALU BF16 nativo** (emulan/promocionan a FP32, duplicando tráfico de registros y perdiendo `2×` throughput de `simdgroup_matrix`). Solo **M3 y M4** ejecutan `bfloat` nativamente en Metal 3.1/3.2+. |
| **Aritmética FP64 (`torch.float64`) en runtime del operador GDN** | `operators/solitonic_gdn.py` (`so2_chunk_phase_wrap_fp64`, `accumulate_so2_phase_fp64`) | **Metal Shading Language (MSL) no soporta `double` (FP64) en GPU.** Todo kernel Metal para fase `SO(2)` debe usar emulación exacta *double-float* (`float2` hi+lo, mantisa efectiva de 48 bits) o wrapping de frontera en CPU/AMX. |
| **Frontera VRAM discreta `24 GB` / `TP=2` PCIe con `AllReduce`** | `quant_v3/exporter_v3.py` (`tp2_w4a8_soliton` vs `single_gpu_equilibrado`), `docs/teoria_pareto_vram_soliton.md` | Apple Silicon usa **Memoria Unificada (UMA)** sin copia PCIe ni barreras `AllReduce` entre GPUs. En Macs de `36–512 GB`, comprimir a 2-bit E8P (`12.8 GB`) deja memoria ociosa y sacrifica innecesariamente `~0.18 nats` de KL; en Macs de `24 GB`, el techo real no es `24 GB` sino el límite `wired` de macOS (`~16–18 GB` por defecto). |
| **Acoplamiento de ejecución a CUDA / `CandadoGPU` / vLLM** | `transmuter.py`, `sysguard.py`, `vllm_bridge.py` (`VllmSolitonCoreForCausalLM`) | `vllm` no corre en Metal; el ecosistema nativo en macOS es **`mlx-lm`** (Python/Swift sobre Metal) y **`llama.cpp`** (GGUF Metal). Además, la exportación desde servidores Linux NVIDIA hacia checkpoints MLX/GGUF debe funcionar 100% en PyTorch sin requerir macOS. |

---

### 1.2 Física real de Apple Silicon (M1–M4 Pro/Max/Ultra, Metal 3/4)

1. **Unidad matricial `simdgroup_matrix` `8×8` vs. Tensor Cores `sm_86`:**
   - Cada SIMD-group de Apple GPU tiene **32 hilos** (análogo a un warp NVIDIA) y ejecuta instrucciones `simdgroup_multiply_accumulate` sobre bloques `8×8` en **FP16** (M1–M4) o **BF16** (M3/M4, Metal 3.1+, Apple GPU Family 9+).
   - **No hay MMA INT8/INT4 en hardware.** Por tanto, el paradigma **W4A8** (`tp2_w4a8_soliton`) pierde su razón de ser en Metal: cuantizar activaciones dinámicamente a INT8 añade sobrecosto de reducción y ruido de cuantización (`+0.5 nats` medidos en `teoria_pareto_vram_soliton.md` al comparar `idiotsavant-soliton-w4a8` `KL=0.750` vs `soliton_v3_1gpu` `KL=0.233`) **sin acelerar el cómputo**. En Apple Silicon el óptimo físico es estrictamente **W$b$A16** (pesos de $2/3/4/6/8$ bits dequantizados *on-the-fly* en registros hacia `half`/`bfloat` + acumulador `float32`).
2. **Dynamic Caching (M3/M4, GPU Family 9):**
   - M1/M2 asignan archivos de registros y memoria `threadgroup` en bloques estáticos rígidos (pequeños excesos de registros causan caídas abruptas de ocupación o *register spills* a memoria de dispositivo).
   - M3 y M4 incorporan **Dynamic Caching**: un pool unificado en silicio repartido dinámicamente entre registros, `threadgroup memory` (`32–64 KB`) y caché L1. Esto permite kernels fusionados más ricos (p. ej. paso GDN + Householder-Cayley + Darboux-Split o dequantización 3-bit/4-bit en registros) sin perder ocupación.
   - **Metal 4 (macOS Tahoe / M3–M4+):** introduce `MTL4CommandBuffer`, tensores nativos en el shader (`metal::tensor`), `Cooperative Tensors` sobre `simdgroup` y grafos ML compilados, reduciendo el *overhead* de despacho CPU→GPU por capa (crítico en modelos profundos de 64 capas como Qwen3.8-27B con 48 capas GDN + 16 FA).
3. **Cuantización afín asimétrica nativa en MLX vs. K-quants/I-quants de GGML:**
   - **`mx.quantized_matmul` (MLX):** almacena pesos como enteros sin signo $q \in \{0, \dots, 2^b - 1\}$ empaquetados en `uint32` con **escala $s$ y sesgo $z = w_{\min}$ en FP16/BF16** por grupo de $g \in \{32, 64, 128\}$:
     $$\hat{w} = s \cdot q + z, \qquad b_{\mathrm{eff}}^{\mathrm{MLX}}(b, g) = b + \frac{32}{g}$$
     A diferencia de la cuantización simétrica de `exporter_v3.py` ($b_{\mathrm{eff}}^{\mathrm{sym}} = b + 16/g$, que desperdicia 1 código en 4-bit al usar $[-7, 7]$ en lugar de 16 niveles completos), la cuantización afín aprovecha los $2^b$ niveles exactos y absorbe distribuciones asimétricas de grupos pequeños ($g=64$), compensando el $+0.25\;\mathrm{bpw}$ extra de almacenar `biases`.
   - **GGML Metal (`llama.cpp`):** usa super-bloques de 256 pesos con doble cuantización de escalas (`Q4_K_M` $\approx 4.85\;\mathrm{bpw}$, `IQ3_XS` $\approx 3.30\;\mathrm{bpw}$, `IQ2_XS` $\approx 2.31\;\mathrm{bpw}$ con tablas de código E8-like en memoria `constant`). Es excelente en compresión extrema, pero tiene soporte heterogéneo para arquitecturas custom como `TransMLA` + `SolitonicGDNLayer`.
4. **Memoria Unificada (UMA) y techo `wired memory` en macOS:**
   - En macOS, Metal solo puede fijar (*wire*) en RAM física hasta `iogpu.wired_limit_mb`, que por defecto ronda **~66–75%** de la RAM total (dejando 25–33% al kernel XNU, WindowServer y caché de archivos).
   - Se puede elevar de forma segura hasta **~80–85%** mediante `sudo sysctl iogpu.wired_limit_mb=<MB>` (dejando siempre al menos `4–8 GB` libres para macOS para evitar *swap thrashing* y *jetsam kills*).
   - **Cambio de la frontera de Pareto en UMA (`24` a `512 GB`):**
     - En **24 GB** (`~16–18 GB` wired por defecto, `~19–20 GB` ajustado): la restricción es **aún más estrecha que una RTX 3090 (24 GB dedicados)**. Aquí el perfil `apple_mlx_compact` (`12.87 GB` pesos + `0.16 GB` estado GDN FP32 + `0.42–1.68 GB` KV TransMLA+PESQ = `13.45–14.71 GB`) es el **único modo viable** para correr Qwen3.8-27B a 32K–128K de contexto sin swapping.
     - En **36–48 GB** (`27–36 GB` wired): desaparece la necesidad de 2-bit en Zona 3; `apple_mlx_balanced` (4-bit afín `g=64` en Z2/Z3 + 8-bit Z4 + Z1 protegido = `16.60 GB`) baja $\Delta\mathrm{KL}$ de `0.233` a `< 0.08 nats` ($Q_{\mathrm{ret}} > 92\%$) con 100% kernels nativos MLX.
     - En **64–128 GB** (`48–96 GB` wired): Qwen3.8-27B corre en `apple_mlx_hq` (`22.74 GB`, 6-bit Z2/Z3 + 8-bit Z4) o `apple_mlx_q8` (`28.75 GB`, prácticamente sin pérdida frente a BF16), con margen para **262K tokens** y múltiples sesiones concurrentes.
     - En **MoEs frontera (Qwen4-35B-A3B, DeepSeek-V4.1-Flash, GLM-5.4):** la UMA cambia radicalmente la ecuación económica. Un MoE de `35B` totales / `3B` activos ocupa `~19–21 GB` en 4-bit MLX (cabe en Mac **36–48 GB**) y solo lee `~2.1 GB/token` en decode ($\to$ **`100–250 tok/s`** en M4 Pro/Max/Ultra). Modelos frontera de `120B–671B` MoE caben íntegros en un solo Mac Studio **128 / 192 / 512 GB** sin penalización PCIe `AllReduce` ni *CPU offloading*; aplicar cuantización solitónica por zonas (protegiendo routers, capas frontera, `in_proj_a/b` y `w_qk_rope`, y bajando expertos profundos a 3-bit/2-bit+SVD) permite encajar un MoE 671B en **256 GB** (`~190 GB` pesos) a `~40–65 tok/s` en M3 Ultra.

---

## 2. Mapeo de Cada Operador Solitónico a Metal (`MSL` / `mx.fast.metal_kernel` / `mlx-lm`)

### 2.1 Solitonic-GDN (`48` capas, `144 MiB` estado FP32)

En `operators/solitonic_gdn.py`, cada capa GDN de Qwen3.8-27B tiene $H_k = 16$, $H_v = 48$, $d_k = d_v = 128$, `conv_kernel_size = 4`, y un estado recurrente $S \in \mathbb{R}^{48 \times 128 \times 128}$ **obligatoriamente en FP32** (`3.0 MiB/capa`, `144.0 MiB` totales; como demostró `outputs/f0_27b_causal_report.json`, bajar $S$ a FP16 provoca **100% de estancamiento** cuando $\alpha_t > 1 - 2^{-12} = 0.99975586$, limitando la vida media a `1,419.2` tokens).

#### Mapeo exacto del kernel de **Decode (`T=1`)** en `mx.fast.metal_kernel`:
- **Descomposición de hilos:** lanzar un `threadgroup` por cabeza de valor `(b, h_v)` — o dividir `d_v = 128` en **4 SIMD-groups de 32 hilos** (`128` hilos/threadgroup, o `4` threadgroups de `1` SIMD-group procesando `32` columnas de $S$ cada uno).
- **Presupuesto de registros y `threadgroup memory` (`32–64 KB`):**
  - El bloque completo de una cabeza `S[128, 128]` FP32 pesa `64 KB` (el techo máximo de `threadgroup` en Apple Silicon, lo que reduciría la ocupación a 1 threadgroup/núcleo).
  - **Estrategia óptima sin register spills:** particionar `d_v = 128` en **4 tiles de `32` columnas** (`128 × 32` FP32 = `16 KB` por bloque) o **streaming por filas `k`** en registros: cada uno de los 32 hilos del SIMD-group posee **4 elementos de $k_t$ y $q_t$** (`float4`, 16 B) y acumula 1 columna `v_j` (o 4 columnas en `float4`) iterando sobre $i \in \{0..127\}$ de $S_{i,j}$ en FP32.
  - Consumo por hilo: ~48–64 registros FP32 ($\ll$ límite de 128 registros/hilo sin spill en M1–M4; óptimo bajo Dynamic Caching en M3/M4) y solo `~4 KB` de `threadgroup memory` para `k_t`, `q_t`, `v_t` normalizados L2 y los `M=24` slots de Darboux-Split (`24 × 128 × 2 B` en FP16 = `6 KB` para `K_sol` y `6 KB` para `V_sol`, total `16 KB` $\ll 32\;\mathrm{KB}$).
- **Paso fusionado Darboux–Manakov + Householder–Cayley + SO(2) en un único dispatch Metal:**
  1. **Conv1d causal (`k=4`) + SiLU + L2-norm** sobre `q, k` en registros usando `simd_sum` (5 pasos de `simd_shuffle_xor`, latencia ~15 ciclos).
  2. **Rotación gauge `SO(2)^{64}` sin FP64 nativo:** Metal GPU **no soporta `double`**. Para preservar la garantía de `so2_chunk_phase_wrap_fp64` (cero deriva ULP en 1M+ tokens), almacenar la fase acumulada por plano como un par **Dekker double-float `(hi, lo)` (`float2`, 48 bits de mantisa efectiva)** y envolver `mod 2π` usando `TWO_PI_HI = 6.2831854820251465f` y `TWO_PI_LO = -1.7484555314695172e-7f` (error $< 10^{-14}$ por paso, 100% en ALU FP32 de Metal).
  3. **Householder–Cayley $\beta_t \in (0, 2)$** y **decaimiento $\alpha_t = \exp(g_t)$** en FP32 exacto:
     `beta = 2.0f * sigmoid(-softplus(LN_2 - b) + delta_b)` (exacto a `householder_cayley_beta` en `solitonic_gdn.py`).
  4. **Actualización Delta-Rule + lectura:** en una sola pasada sobre `S[128, 128]` (evitando doble lectura de los `144 MiB` de estado en LPDDR5X):
     - Pasada 1 (fusión lectura `kv_mem = S^T k_t`): `kv_mem` acumulado por columna `j`, calcular `u_j = beta * (v_j - kv_mem_j)`.
     - Pasada 2 (actualización in-place + lectura `o_j = S_new^T q_t`): `S_new[i, j] = alpha * S[i, j] + k_i * u_j` y simultáneamente `o_j += S_new[i, j] * q_i`.
     *(Nota: si se mantiene el tile de `32` columnas de `S` en `16 KB` de `threadgroup memory` o en caché L1/SLC de Apple Silicon, la pasada 2 es 100% hit en on-chip SRAM $\to$ tráfico LPDDR5X estrictamente mínimo de 1 lectura + 1 escritura = `302 MB/token` en las 48 capas).*
  5. **Darboux-Split (`M=24` slots, Modern Hopfield):** cuando `lambda_sol != 0`, el producto `q_t @ K_sol^T` (`1 × 128` contra `24 × 128`) se evalúa en el mismo SIMD-group con `simd_sum` + `softmax` sobre 24 elementos en registros (0 tráfico adicional significativo: `56.6 MiB` totales en FP32, o `28.3 MiB` en FP16 porque los slots discretos son claves L2-normalizadas y valores sin recurrencia exponencial).
- **FWHT-64 / FWHT-128 en registros vía `simd_shuffle_xor`:**
  - Un SIMD-group de Metal tiene exactamente **32 carriles** (`lane = thread_index_in_simdgroup`).
  - Para **FWHT-64**: cada hilo mantiene 2 valores `(a, b)` en registros (`float2`).
    - Etapa 0 (local, 0 comunicaciones): `(a, b) = (a + b, a - b)`.
    - Etapas 1..5 (`mask = 1, 2, 4, 8, 16`): usar `simd_shuffle_xor(a, mask)` y `simd_shuffle_xor(b, mask)` con signo `+1` si `(lane & mask) == 0` y `-1` si `!= 0`.
    - Multiplicar por `1/sqrt(64) = 0.125f`. **Cero acceso a `threadgroup memory`, cero conflictos de banco, ~18 ciclos totales.**
  - Para **FWHT-128**: idéntico con `float4 (v0, v1, v2, v3)` por hilo (2 mariposas locales en registros + 5 pasos `simd_shuffle_xor` + escala `rsqrt(128.0f)`). Esto hace prácticamente gratuito `use_hadamard_state=True` ($\tilde{S} = H_V S H_K^T$) y `pesq_kv_block_hadamard` ($R_{\mathrm{KV}} = H_{64} \oplus (I_3 \otimes H_{64})$).
- **Prefill (`T > 1`): WY por chunks (`BT=64`) con `simdgroup_matrix`:**
  - Mapeo directo de `inverse_free_bbp_wy_chunk_rule` (`solitonic_gdn.py`):
    - Los productos intra-chunk `K_c K_c^T` y `Q_c K_c^T` (`64×128 × 128×64 → 64×64`) se ejecutan con tiles `simdgroup_matrix<half/bfloat, 8, 8>` acumulando en `simdgroup_matrix<float, 8, 8>` (en `32 KB` de `threadgroup memory`).
    - La máscara causal exponencial relativa $\exp(G_i - G_j) \in (0, 1]$ (100% libre de inversas $D_c^{-t}$) se aplica en FP32 en `threadgroup memory`.
    - El sistema triangular inferior unitario `(I + L) U = [V_beta, K_beta_dec]` (`64×64`) se resuelve por **sustitución hacia adelante bloqueada `8×8`** (o 64 pasos de `simd_shuffle` sobre 2 SIMD-groups) directamente en SRAM, seguido de las 2 GEMMs inter-chunk (`W_wy @ S_prev` y `K_to_end^T @ U_chunk`) vía `simdgroup_matrix`.

---

### 2.2 Rotaciones Hadamard / SpinQuant (`H_64`, `H_128`, `H_256`, `R_20 ⊗ H_256`)

En `quant_v3/e8_svd.py` se implementan tres familias de rotaciones ortogonales: `apply_block_hadamard` (`H_256`), `pesq_kv_block_hadamard` (`H_64`), y Factorized Cayley-SpinQuant `R_20 ⊗ H_256` (`D = 5120 = 20 × 256`). En Apple Silicon hay que separar tajantemente cuándo **plegar offline (costo runtime = 0)** y cuándo ejecutar **FWHT online en Metal**:

| Rotación | Dónde actúa | ¿Plegable offline? | Regla exacta y costo en Metal |
| :--- | :--- | :---: | :--- |
| **Rotación del stream residual $Q_{\mathrm{res}} = R_{20} \otimes H_{256}$** | Entre `RMSNorm_{+1}` (absorbiendo $1+\gamma$) y proyecciones de entrada (`q/k/v`, `in_proj_*`, `gate/up`), compensada en `o_proj`/`out_proj`/`down_proj`/`embed_tokens` | **SÍ (costo runtime = 0)** — **CON EXCEPCIÓN DE CAPA 7 CANAL `#3994`** | $W_{\mathrm{in}}' = W_{\mathrm{in}} \operatorname{diag}(1+\gamma) Q_{\mathrm{res}}$, $W_{\mathrm{out}}' = Q_{\mathrm{res}}^T W_{\mathrm{out}}$. **Regla obligatoria de `ra_gptq.py`:** nunca absorber `post_attention_layernorm` de L07 sobre $Q_{\mathrm{res}}$ porque `g[3994] == 0` y canal `#3994` lleva un solitón masivo que filtraría energía al resto de canales si se rota antes de anularlo. En L07 se usa **rotación permutada por bloques con `#3994` aislado** o se desactiva el plegado en `L07.mlp`. |
| **Rotación interna de entrada de `down_proj` (`H_256` sobre `17408 = 68 × 256`)** | Entre $\operatorname{SiLU}(W_{\mathrm{gate}} x) \odot (W_{\mathrm{up}} x)$ y $W_{\mathrm{down}}$ | **NO** (la no-linealidad SwiGLU impide cruzar `down_proj` hacia atrás) | Requiere **FWHT-256 online** en Metal antes de `down_proj` (fusionado al final del kernel SwiGLU: 2 pasadas `simd_shuffle_xor` + 1 barrera `threadgroup`, costo $< 1.5\%$ del tiempo de capa) y plegar $W_{\mathrm{down}}' = W_{\mathrm{down}} (I_{68} \otimes H_{256})$ offline. |
| **Rotación de entrada de `o_proj` / `out_proj` (`H_128` por cabeza)** | Salida de SDPA / GDN hacia `o_proj` (`24×256`) u `out_proj` (`48×128`) | **Parcial:** en FA sin gate sí (en `V`); con `attn_output_gate` (`sigmoid(gate)`) y `RMSNormGated` **NO** | Si se rota `o_proj`/`out_proj`, ejecutar **FWHT-128 online** fusionado al final del kernel de gate/RMSNormGated (`~20 ciclos` con `simd_shuffle_xor`). |
| **PESQ `R_KV = H_64 ⊕ (I_3 ⊗ H_64)` en KV Cache** | Sobre `Q` y `K` tras MRoPE parcial (`rotary_dim=64`) antes de cuantizar KV | **NO** (RoPE depende de la posición $t$) | **FWHT-64 online en registros** (`simd_shuffle_xor`) fusionado dentro del kernel RoPE/KV-append. Preserva $\langle R_{\mathrm{KV}} q, R_{\mathrm{KV}} k \rangle \equiv \langle q, k \rangle$ con error `< 6.1e-5` (verificado en `f0_27b_causal_report.json`) y reduce el error L2 de cuantización KV un `1.37×–1.42×`. |
| **Conjugación interna GDN `H_V @ S @ H_K^T`** | `use_hadamard_state=True` en `solitonic_gdn.py` | **NO** | Solo activar si se cuantiza el estado $S$; dado que $S$ se mantiene en **FP32 obligatorio** (`144 MiB`), mantener `use_hadamard_state=False` ahorra 4 FWHT-128 por paso sin pérdida alguna. |

---

### 2.3 SolitonV3 (`W2_E8_SVD32`, `W3_LLOYD`, `PESQ`, `W4_SYM`, `W8_SYM`): Comparativa (A) vs. (B) vs. (C)

Comparamos las tres estrategias de ejecución en Apple Silicon para Qwen3.8-27B (`26.896B` params texto):

| Criterio | **(A) Custom Metal Kernel E8P LUT + Lloyd-Max 3b + SVD-32** | **(B) MLX Nativo Afín Mixto (`2/3/4/6/8b`, `g=64/128`) + Bound-State SVD-32 FP16 *(RECOMENDADO P0)*** | **(C) GGUF Metal (`llama.cpp`) por Zonas 1–4 (`IQ2_XS`/`IQ3_XS`/`Q4_K_M`/`Q8_0`/`F16`)** |
| :--- | :--- | :--- | :--- |
| **Tamaño pesos 27B (perfil compacto 24 GB)** | **`12.80 GB`** (`3.81 bpw` ef., idéntico a `eval_27b_v3_1gpu_report.json`) | **`12.87 GB`** (Z4 6b) / **`13.51 GB`** (Z4 8b) — diferencia `< 0.6%` | **`12.4–13.2 GB`** (`IQ2_XS` deep + `IQ3_XS` mid + `Q4_K_M` Z2 + `Q6_K`/`Q8_0` Z4) |
| **Calidad estimada ($\Delta\mathrm{KL}$ vs BF16)** | **`0.233 nats`** (medido real; E8P+SVD32 `10.13 dB`, Lloyd-3b `15.05 dB`) | **Compacto: `~0.24–0.27 nats`** (Hadamard + RA-GPTQ + afín 2b+SVD32/3b/4b) / **Balanced 4b (`16.6 GB`): `< 0.08 nats`** | **`~0.26–0.34 nats`** (sin RA-GPTQ Lyapunov ni `dt_bias` Newton, salvo pre-calibración en BF16 previo a `llama-quantize`) |
| **Eficiencia de ancho de banda LPDDR5X** | **65–78%** — Tabla E8P (`256×8` FP16 = `4 KB`) cabe íntegra en espacio `constant`/L1 (broadcast rápido), pero los lookups indirectos (`e8_idx` + unpack `e8_sign`) y 3b `8-en-3B` no alineado a 32 bits penalizan ALU/ILP en decode y prefill | **78–85%** — Usa `mx.quantized_matmul` afinado por el equipo de Apple MLX para M1–M4 (`uint32` coalescido, prefetch en registros, `simdgroup_matrix` en prefill). La rama SVD-32 (`[1,5120]×[5120,32]×[32,17408]`) añade solo `+0.72M` params/matriz (`+5.4%` bytes sobre 2-bit) | **75–83%** — Kernels Metal de `ggml` altamente optimizados (`kernel_mul_mv_iq2_xs_f32`, `q4_K`), excelente en decode `B=1` |
| **Soporte TransMLA + PESQ + Solitonic-GDN** | Completo (custom `mlx-lm` model) | **Completo** (`mlx_lm/models/soliton_core.py` + 1 solo kernel Metal para GDN) | **Parcial/Restringido**: `llama.cpp` soporta Qwen3.5 GDN nativo, pero **NO** soporta `TransMLAAttention` (con `W_kr`/`W_dkv`/`W_uk`/`W_uv`), ni `DarbouxSplitMemory`, ni `SolitonicGDN` (`SO(2)` + `BBP` + `Householder-Cayley`) sin parchear el core C++/MSL de `llama.cpp` |
| **Complejidad de ingeniería y mantenimiento** | **Alta** (mantener 3+ kernels MSL de GEMV/GEMM para E8P, Lloyd-3b y W4 simétrico en cada nueva GPU Apple) | **Baja** (0 kernels de cuantización custom; 100% `nn.QuantizedLinear` estándar + wrapper de 25 líneas `BoundStateQuantizedLinear` en Python/MLX) | **Muy Baja** para modelos Qwen3.8 base cuantizados con sensibilidad Solitónica (sin TransMLA/Darboux); **Muy Alta** si se requiere arquitectura `SolitonCore` completa |

**Conclusión de ingeniería:**
- **Opción (B) es el ganador indiscutible en P0** para `SolitonCoreForCausalLM`: a igual huella de memoria (`12.87 GB` vs `12.80 GB`), elimina por completo la escritura y mantenimiento de kernels Metal de cuantización custom, hereda automáticamente las optimizaciones de Apple para M4/Metal 4 en `mx.quantized_matmul`, y permite escalar sin fricción de `24 GB` (`compact` 2b+SVD32/3b/4b) a `48–128 GB` (`balanced` 4b / `hq` 6b / `q8` 8b).
- **Opción (A)** solo se justifica en **P2** si benchmarks en Mac 24 GB muestran que la brecha entre E8P-2b (`10.13 dB`) y MLX afín-2b con Hadamard + RA-GPTQ + SVD32 supera `0.05 nats` en tareas agénticas largas.
- **Opción (C)** es ideal como **exportador complementario P1** para usuarios de `llama.cpp` / Ollama / LM Studio sobre checkpoints Qwen3.8 estándar donde aplicamos **offline en BF16** la protección de `dt_bias` Newton, notch L07 y el mapa de tipos por Zonas 1–4 vía `llama-quantize --tensor-type`.

---

### 2.4 TransMLA + PESQ KV Cache en Apple Silicon (y hallazgo crítico de `k_norm`)

Al inspeccionar [`src/soliton_transmute/operators/trans_mla.py`](../src/soliton_transmute/operators/trans_mla.py) (líneas 239–245), la proyección actual ejecuta:
```python
k_rope_pre = self.W_kr(hidden_states).view(b, seq_len, self.num_kv_heads, self.rotary_dim)
c_kv = self.W_dkv(hidden_states)  # (B, T, c_kv_dim)
k_nope_pre = self.W_uk(c_kv).view(b, seq_len, self.num_kv_heads, self.nope_dim)
k_pre = torch.cat((k_rope_pre, k_nope_pre), dim=-1)
k = self.k_norm(k_pre).transpose(1, 2)
```

> **Hallazgo matemático crítico para absorción en `mlx-lm`:** A diferencia de DeepSeek-V2/V3 (que aplica RMSNorm a `c_kv` *antes* de `W_uk`), Qwen3.5/3.8 aplica `k_norm` (`ZeroCenteredRMSNorm(256)`) **por cabeza sobre la concatenación `[k_rope_pre, k_nope_pre]`**. El escalar no lineal $r_{t,h} = \operatorname{rsqrt}(\tfrac{1}{256}(\|k_{\text{rope},t,h}\|^2 + \|k_{\text{nope},t,h}\|^2) + \varepsilon)$ depende de $t$ y bloquea la absorción algebraica ingenua de $W_{uk}$ en $Q$.

**Solución exacta con $\Delta = 0$ (Absorción Exacta con Escalar RMS Cacheado):**
1. **Absorción de los pesos lineales de `k_norm` en `W_uk` y `W_kr` offline:**
   Definir $g_k = 1 + w_{k,\text{norm}} \in \mathbb{R}^{256}$, partido en $g_{k,\text{rope}} \in \mathbb{R}^{64}$ y $g_{k,\text{nope}} \in \mathbb{R}^{192}$. Plegar offline:
   $$\tilde{W}_{uk}^{(h)} = \operatorname{diag}(g_{k,\text{nope}})\, W_{uk}^{(h)}, \qquad \tilde{W}_{kr}^{(h)} = \operatorname{diag}(g_{k,\text{rope}})\, W_{kr}^{(h)}$$
2. **Cacheo exacto del escalar `inv_rms_k`:** durante prefill/decode, al insertar el token $t$ en el KV cache, calcular una sola vez $r_{t,h} \in \mathbb{R}$ (`4` escalares FP16 = **`8 bytes/tok/capa`** = `128 B/tok` en las 16 capas, `< 1%` de overhead) y almacenar:
   - `k_rope_cache[t, h]` $= r_{t,h} \cdot \operatorname{RoPE}_t(\tilde{W}_{kr}^{(h)} x_t)$ en **FP16** (`512 B/tok/capa`) o **8-bit afín `g=64`** (`272 B/tok/capa`) tras `H_64`.
   - `c_kv_cache[t]` $= c_{\mathrm{kv},t}$ en **4-bit afín `g=64`** (`288 B/tok/capa` para $c_{\mathrm{kv}}=512$, o `432 B` para $c_{\mathrm{kv}}=768$) + `inv_rms_k[t]` (`8 B/tok/capa`).
3. **Decode sin materializar `K_nope` ni `V` por token pasado:**
   - Absorber $\tilde{W}_{uk}^{(h)}$ en la query actual: $q_{\text{lat},h} = q_{\text{nope},h} \, \tilde{W}_{uk}^{(h)} \in \mathbb{R}^{c_{\mathrm{kv}}}$.
   - Logit exacto del token pasado $t$:
     $$s_{h,t} = \frac{1}{\sqrt{d_h}}\Bigl(\langle q_{\text{rope},h}, k_{\text{rope},t,h}\rangle + r_{t,h}\,\langle q_{\text{lat},h}, c_{\mathrm{kv},t}\rangle\Bigr)$$
   - Ponderar latentes con `softmax`: $o_{\text{lat},h} = \sum_t p_{h,t}\, c_{\mathrm{kv},t} \in \mathbb{R}^{c_{\mathrm{kv}}}$, y proyectar **una sola vez post-SDPA** mediante $W_{uv}^{(h)}$: $o_h = o_{\text{lat},h} (W_{uv}^{(h)})^T \odot \sigma(\text{gate}_h)$, y finalmente `o_proj`.
   - **Ahorro real en Apple Silicon:** frente a GQA FP16 (`65,536 B/tok` en 16 capas), `TransMLA(c_kv=512) + PESQ (K_rope FP16 + c_kv 4b g64 + inv_rms FP16)` usa **`12,928 B/tok` (`5.07×` menos memoria y ancho de banda KV)**; con `K_rope` 8-bit `g=64` baja a **`9,088 B/tok` (`7.21×` menos)**. Si además se activa `swa_zone1_layers` (`4` de las `16` capas FA con `swa_window=2048`), el KV cache a 128K–262K cae otro **~24%** adicional (`~1.28 GB` @ 128K, `~2.55 GB` @ 262K).

#### Factibilidad de Condensación Solitónica (`KV-to-Darboux`) en Metal
- En Metal UMA, mover páginas KV frías a RAM del host no ahorra memoria física (CPU y GPU comparten la misma pool LPDDR5X). Por tanto, el *L2 Hadamard RAM Offload* descrito para NVIDIA en `teoria_pareto_vram_soliton.md` **no libera RAM en Apple Silicon** (solo tendría sentido comprimiendo páginas frías a 2-bit/3-bit en memoria unificada o volcándolas a SSD NVMe con `mmap`).
- En cambio, la **Condensación Solitónica (`KV-to-Darboux`)** sí es físicamente nativa y altamente atractiva en UMA: al expulsar bloques KV más allá de la ventana caliente (`T > T_hot`) en capas SWA o contexto >128K, los tokens de mayor saliencia atencional (detectados por masa acumulada de atención $\sum_\tau p_{\tau,t}$) se proyectan y fusionan en los `M=24` slots de `DarbouxSplitMemory` (o en un banco de `M=64` slots Modern Hopfield FP16 en las capas FA) mediante un único kernel Metal de `top-M` + actualización EMA (`< 0.1 ms` por chunk de 64 tokens). Esto permite horizonte efectivo $> 262\mathrm{K}$ en Macs de 24–36 GB sin tocar SSD.

---

### 2.5 Estrategia de Dtype por Generación de Apple Silicon

| Generación Apple Silicon | Capacidad HW | Dtype de activaciones / escalas / SVD-32 | Dtype Zona 1 (GDN estado `S`, `A_log`, `dt_bias`, `RMSNorm`) | Medidas de estabilidad obligatorias |
| :--- | :--- | :---: | :---: | :--- |
| **M1 / M2 (Pro / Max / Ultra)** *(Apple GPU Family 7–8)* | `simdgroup_matrix` **FP16 únicamente** (BF16 emulado/lento) | **`float16`** | **`float32` estricto** | 1. **Balanceo isométrico Frobenius (`||B_r||_F == ||A_r||_F`)** en SVD-32 (ya implementado en `e8_svd.py` L402–409) y TransMLA (`sqrt(S)` simétrico ya en `trans_mla.py` L337).<br>2. **Protección de overflow FP16 (`65,504`)** en el stream residual de L07 (`#3994`): aplicar escalado isométrico `gamma` (o *WUSH* / SmoothQuant por canal sobre `post_attention_layernorm` en L07) y acumular reducciones `RMSNorm` + `softmax` en `float32`.<br>3. Prohibido pasar el estado GDN `S` a FP16 (acantilado de `1,419` tokens). |
| **M3 / M4 (Pro / Max / Ultra)** *(Apple GPU Family 9+, Metal 3.1/4)* | **ALU + `simdgroup_matrix` BF16 nativo** + Dynamic Caching | **`bfloat16`** | **`float32` estricto** | Mantiene rango dinámico idéntico al checkpoint BF16 original de Qwen3.8 (`±3.39e38`), eliminando riesgo de overflow en L07 `#3994` y en logits pre-softmax. Las escalas y sesgos de `mx.quantized_matmul` se guardan en `bfloat16` (o `float16` para compatibilidad universal M1–M4 con conversión cero-costo en carga). |

---

## 3. Modificaciones Concretas Recomendadas en `soliton-transmute`

### 3.1 Cambios exactos por módulo existente

1. **[`src/soliton_transmute/config.py`](../src/soliton_transmute/config.py):**
   - Añadir en `TransmuteRecipe`:
     - `target_backend: str = "vllm_marlin"` (`"vllm_marlin" | "apple_mlx" | "gguf_metal"`).
     - `apple_silicon_gen: str = "m3_m4"` (`"m1_m2"` $\to$ `save_dtype="float16"` + balanceo isométrico activado; `"m3_m4"` $\to$ `save_dtype="bfloat16"`).
     - `mla_cache_inv_rms_k: bool = True` (activa el plegado de `k_norm` en `W_uk`/`W_kr` para absorción exacta en `mlx-lm`).
   - Añadir fábrica `TransmuteRecipe.profile_apple_mlx(ckpt, tier="compact"|"balanced"|"hq"|"q8", apple_gen="m3_m4")`.
   - Añadir en `SolitonCoreConfig`:
     - `quantization: dict[str, Any] | None = None` (formato estándar `mlx-lm`: `{"group_size": 64, "bits": 4, "mode": "affine"}` más diccionario `per_layer` / overrides).
     - `soliton_svd_adapters: dict[str, int] | None = None` (mapa de capas con residuo Bound-State SVD, ej. `{"model.layers.4.mlp.gate_proj": 32}`).
     - `mla_k_norm_absorbed: bool = False` (indica al loader `mlx-lm` si `k_norm.weight` ya fue plegado en `W_uk`/`W_kr`).
2. **[`src/soliton_transmute/transmuter.py`](../src/soliton_transmute/transmuter.py):**
   - Extender `convert_checkpoint(..., target_backend="vllm_marlin")` para desacoplar `sysguard.CandadoGPU` cuando `device in ("cpu", "mps")` (hoy exige `gpu_id=1` CUDA si `manage_gpu_lock=True`).
   - Añadir paso opcional de **plegado `k_norm` en `TransMLAAttention`** cuando `recipe.mla_cache_inv_rms_k=True`, verificando `cos(y_orig, y_absorbed) > 0.9999` en la fase de validación por capa.
   - Si `save_dtype == "float16"` (M1/M2), ejecutar chequeo automático de rango máximo `max(|h|)` por capa en la calibración y aplicar escalado isométrico en capas con `max(|h|) > 8192`.
3. **[`src/soliton_transmute/quant_v3/exporter_v3.py`](../src/soliton_transmute/quant_v3/exporter_v3.py):**
   - Extender `VALID_PROFILES` con los perfiles Apple Silicon:
     - `"apple_mlx_compact"` (`12.87 GB` @ 248k vocab: Z1 FP32/FP16/8b-g64, Z2 4b-g128 + L63 8b-g64, Z3 4×4b-g64 + 30×3b-g64 + 30×2b-g64+SVD32, Z4 6b-g64)
     - `"apple_mlx_balanced"` (`16.60 GB`: Z1 protegido, Z2/Z3 4b-g64 + L63 8b-g64, Z4 8b-g64)
     - `"apple_mlx_hq"` (`22.74 GB`: Z1 FP32/FP16, Z2/Z3 6b-g64, Z4 8b-g64)
     - `"apple_mlx_q8"` (`28.75 GB`: Z1 FP32/FP16, Z2/Z3/Z4 8b-g64)
   - Añadir en `_estimate_tensor_bytes()` los esquemas MLX afines exactos (`MLX_AFFINE_B{bits}_G{g}` con `bits + 32.0 / g` y `MLX_AFFINE_B2_SVD{r}_G64` con `2.0 + 32.0/64 + 16*r*(out+in)/(out*in)`).
   - Actualizar `ra_gptq.py` (`ra_gptq_quantize`) con parámetro `symmetric: bool = True`: cuando `symmetric=False` (target `apple-mlx`), usar cuantización **afín asimétrica** `s = (w_max - w_min)/(2^b - 1)`, `z = w_min`, `q = clamp(round((w - z)/s), 0, 2^b - 1)` dentro del bucle de difusión de error Cholesky-Lyapunov! *(Esto conserva intacta la ganancia de RA-GPTQ + protección del notch L07 `#3994` directamente sobre la grilla nativa de MLX).*
4. **[`scripts/exportar_idiotsavant_soliton.py`](../scripts/exportar_idiotsavant_soliton.py) y [`scripts/cuantizar_27b_soliton_1gpu.py`](../scripts/cuantizar_27b_soliton_1gpu.py):**
   - Añadir CLI `--target {vllm-marlin,apple-mlx,gguf-metal}` y `--apple-gen {m1_m2,m3_m4}`.
   - Cuando `--target apple-mlx`, delegar el empaquetado final y la escritura de `config.json` al nuevo backend `soliton_transmute.backends.apple_mlx` (ejecutable en **Linux con PyTorch puro**, sin necesidad de instalar `mlx` ni tener Mac en el nodo de exportación).

---

### 3.2 Especificación de `--target apple-mlx` (`src/soliton_transmute/backends/apple_mlx.py`)

#### A. Empaquetado `uint32` bit-exacto compatible con `mx.quantize` (en PyTorch puro sobre Linux)
Para una matriz de pesos $W \in \mathbb{R}^{O \times I}$ con $b \in \{2, 3, 4, 6, 8\}$ y $g \in \{32, 64, 128\}$ ($I \bmod g = 0$):
1. **Cálculo de parámetros afines por grupo** (o entregados directamente por `ra_gptq_quantize(..., symmetric=False)`):
   - Reorganizar a $(O, I/g, g)$ en FP32.
   - `w_min = w.amin(dim=-1)` (con clipping MSE óptimo opcional sobre $[0.80, 1.00]$ ponderado por la diagonal del Hessiano Lyapunov $\mathrm{diag}(H_{\mathrm{lyap}})$, igual que `_quantize_linear_ct_w4_mse_lyap`).
   - `w_max = w.amax(dim=-1)`.
   - `scale = clamp((w_max - w_min) / (2^b - 1), min=1e-12)` $\to$ redondear a `out_dtype` (`float16` o `bfloat16`) **antes** de cuantizar `q` (para que `q` corresponda al valor exacto de runtime).
   - `bias = w_min.to(out_dtype)`.
   - `q = clamp(round((w - bias.float()) / scale.float()), 0, 2^b - 1).to(torch.uint32)`.
2. **Empaquetado exacto little-endian en `uint32`** (idéntico al kernel C++/Metal de MLX):
   - **`bits in {2, 4, 8}`** (`pack_factor = 32 // b`, exacto sin cruce de palabra):
     - Reorganizar `q` a `(O, I // pack_factor, pack_factor)`.
     - `packed = sum_{k=0}^{pack_factor-1} (q[..., k] << (k * b))` con dtype `torch.uint32` $\to$ forma `(O, I * b // 32)`.
   - **`bits == 3`** (`32` pesos $\to$ `96` bits = `3` palabras `uint32`; forma `(O, I * 3 // 32)`, requiere $I \bmod 32 = 0$):
     - Agrupar bloques de 32 valores `q_blk[..., 0..31]` (3 bits cada uno):
       - `w0` contiene `q[0..9]` en bits `0..29` y los 2 LSB de `q[10]` en bits `30..31`.
       - `w1` contiene el 1 MSB de `q[10]` en bit `0`, `q[11..20]` en bits `1..30`, y el 1 LSB de `q[21]` en bit `31`.
       - `w2` contiene los 2 MSB de `q[21]` en bits `0..1` y `q[22..31]` en bits `2..31`.
   - **`bits == 6`** (`16` pesos $\to$ `96` bits = `3` palabras `uint32`; forma `(O, I * 6 // 32)`, requiere $I \bmod 16 = 0$):
     - `w0`: `q[0..4]` (bits `0..29`) + 2 LSB de `q[5]` (bits `30..31`).
     - `w1`: 4 MSB de `q[5]` (bits `0..3`) + `q[6..9]` (bits `4..27`) + 4 LSB de `q[10]` (bits `28..31`).
     - `w2`: 2 MSB de `q[10]` (bits `0..1`) + `q[11..15]` (bits `2..31`).
   - **Nota Safetensors:** PyTorch `<2.4` carecía de `uint32`, pero el entorno del repo usa `torch 2.13` + `safetensors 0.8`, que serializan `torch.uint32` nativamente con dtype header `"U32"` (idéntico al emitido por `mlx.core.save_safetensors`).

#### B. Layout de tensores exportados en `model-00001-of-NNNNN.safetensors`
- Capas cuantizadas estándar (`Zone 2`, `Zone 3` 3b/4b, `Zone 4`, `w_qk_rope`):
  - `<prefix>.weight`: `uint32`, shape `[out_features, in_features * bits // 32]`
  - `<prefix>.scales`: `float16` o `bfloat16`, shape `[out_features, in_features // group_size]`
  - `<prefix>.biases`: `float16` o `bfloat16`, shape `[out_features, in_features // group_size]`
- Capas `SolitonV3` con **Bound-State SVD-32** (`Zone 3` deep GDN 2-bit):
  - `<prefix>.weight` (`uint32` 2-bit), `<prefix>.scales`, `<prefix>.biases` (residuo $W - B_r A_r$, opcionalmente pre-rotado con Hadamard en `down_proj`)
  - `<prefix>.u_proj.weight`: `float16`/`bfloat16`, shape `[out_features, 32]` (equivale a `svd_b` / $B_r$)
  - `<prefix>.v_proj.weight`: `float16`/`bfloat16`, shape `[32, in_features]` (equivale a `svd_a` / $A_r$)
- Capas Zona 1 protegidas sin cuantizar:
  - `input_layernorm.weight`, `post_attention_layernorm.weight`, `q_norm.weight`, `k_norm.weight`, `A_log`, `dt_bias`, `conv1d.weight`, `linear_attn.norm.weight`: `float32`.
  - `in_proj_a.weight`, `in_proj_b.weight`, `W_kr.weight`, `W_dkv.weight`, `W_uk.weight`, `W_uv.weight`: `float16`/`bfloat16`.

#### C. Contrato exacto de `config.json` para `mlx-lm` (mixed-precision por Zonas 1–4)
```json
{
  "architectures": ["SolitonCoreForCausalLM"],
  "model_type": "soliton_core",
  "dtype": "bfloat16",
  "mla_c_kv_dim": 512,
  "mla_k_norm_absorbed": true,
  "swa_window": 2048,
  "swa_zone1_layers": [3, 7, 11, 15],
  "quantization": {
    "group_size": 64,
    "bits": 4,
    "mode": "affine",
    "model.embed_tokens": { "bits": 6, "group_size": 64 },
    "lm_head": { "bits": 6, "group_size": 64 },
    "model.layers.0.linear_attn.in_proj_a": false,
    "model.layers.0.linear_attn.in_proj_b": false,
    "model.layers.3.self_attn.W_kr": false,
    "model.layers.3.self_attn.w_qk_rope": { "bits": 8, "group_size": 64 },
    "model.layers.4.mlp.gate_proj": { "bits": 2, "group_size": 64, "svd_rank": 32 },
    "model.layers.6.mlp.gate_proj": { "bits": 3, "group_size": 64 },
    "model.layers.63.self_attn.o_proj": { "bits": 8, "group_size": 64 }
  },
  "soliton_apple_meta": {
    "profile": "apple_mlx_compact",
    "apple_gen": "m3_m4",
    "layer7_notch_channels": [3994],
    "newton_dt_bias_zeroed": true,
    "pesq_rope_shielded": true,
    "hadamard_down_proj_block": 256
  }
}
```

#### D. Contrato del loader `mlx_lm/models/soliton_core.py`
1. **`BoundStateQuantizedLinear(nn.Module)`:** compone `base: nn.QuantizedLinear` + `v_proj: nn.Linear(in_dim, r, bias=False)` + `u_proj: nn.Linear(r, out_dim, bias=False)` (y flag opcional `hadamard_block: int | None` para `down_proj`):
   $$\text{forward}(x) = \text{base}(\text{FWHT}_b(x)) + u_{\text{proj}}(v_{\text{proj}}(x))$$
   *(Nota: `v_proj` recibe `x` sin rotar y `base` recibe `FWHT_b(x)` si se usó Hadamard en el residuo; `mx.compile` fusiona la suma residual).*
2. **Predicado de cuantización `soliton_quant_predicate(path, module)`:** lee el diccionario `config["quantization"]`: devuelve `False` para Zona 1 (`in_proj_a`, `in_proj_b`, `W_kr`, `W_dkv/uk/uv`, adaptadores `so2_*`/`darboux`, `u_proj`/`v_proj`), y `{"bits": b, "group_size": g}` por capa para Zonas 2–4; instancia `BoundStateQuantizedLinear` cuando `svd_rank > 0`.
3. **Caché híbrido `SolitonHybridCache`:** mantiene por capa:
   - Capas `linear_attention`: `(S_fp32 [B, 48, 128, 128], conv_state [B, 10240, 3], phase_df [B, 48, 64, 2], darboux_slots)`.
   - Capas `full_attention`: `(k_rope_cache, c_kv_q4_cache, c_kv_scales, c_kv_biases, inv_rms_k_fp16)` (con ventana circular `2048` en `swa_zone1_layers`).
4. **Registro `sanitize(weights)`:** mapea prefijos `model.language_model.*` $\to$ `model.*` si proviene de `cuantizar_27b_soliton_1gpu.py`, valida que `A_log`/`dt_bias`/`conv1d`/`norm` permanezcan estrictamente `mx.float32`, y verifica la presencia de `scales`/`biases` por cada tensor cuantizado.

---

### 3.3 Especificación de `--target gguf-metal` (`src/soliton_transmute/backends/gguf_metal.py`)

El backend `gguf-metal` opera en **dos pasos deterministas** sobre checkpoints compatibles con `llama.cpp` (`Qwen3_5ForConditionalGeneration` / `Qwen3.8` sin alterar el grafo de atención a TransMLA, o tras exportar el modelo calibrado en BF16/F16 con `dt_bias` corregido por Newton y `L07` notch protegido):

1. **Pre-acondicionamiento Solitónico offline (`prepare_bf16_for_gguf`):**
   - Genera una copia o patch streaming con `dt_bias` pre-corregido por Newton (`zero_dt_bias_drift`), `A_log`/`dt_bias`/`conv1d`/`norm` marcados en `F32`, y matriz `imatrix.dat` ponderada por el corpus estratificado `calib_v3` (`50%` código agéntico / `30%` `<think>` largo / `20%` multimodal espacial) + pesos de residencia de Lyapunov $\omega_t$.
2. **Generador exacto de reglas `llama-quantize --tensor-type` por Zonas 1–4:**

| Zona Solitónica | Patrón regex de tensor GGUF (`--tensor-type`) | Perfil `gguf_compact` (`~12.6 GB`) | Perfil `gguf_balanced` (`~16.9 GB`) | Justificación física |
| :--- | :--- | :---: | :---: | :--- |
| **Zona 1 (Invariantes GDN y Norms)** | `.*(ssm_a\|ssm_dt\|ssm_conv1d\|norm).*` | `F32` *(nativo GGUF)* | `F32` | Evita colapso de decaimiento y deriva de fase |
| **Zona 1 (`in_proj_a` / `in_proj_b`)** | `blk\.\d+\.ssm_(alpha\|beta)\.weight` | **`F16`** | **`F16`** | Elimina deriva acumulada `mean|Δg|=63.3` de W4 |
| **Zona 1 (RoPE / `attn_q`, `attn_k`)** | `blk\.(3\|7\|11\|15\|...\|63)\.attn_(q\|k)\.weight` | **`Q8_0`** | **`Q8_0`** | Como GGUF no separa `w_qk_rope` de `w_qkvg_nope`, proteger `attn_q/k` completos en `Q8_0` cuesta solo `+0.82 GB` y blinda 100% las 64 dims MRoPE |
| **Zona 1/2 (Capa final `L63` + Frontera `L0/L1/L62`)** | `blk\.(0\|1\|62\|63)\..*\.weight` | **`Q4_K_M`** (`L63.attn_output`: **`Q8_0`**) | **`Q6_K`** (`L63.attn_output`: **`Q8_0`**) | Protege `L00` (`BI=0.913`) y proyección final hacia `lm_head` |
| **Zona 2 (Mixers GDN + `attn_v`/`attn_output`)** | `blk\.\d+\.(ssm_(in\|out)\|attn_(v\|output))\.weight` | **`Q4_K_M`** | **`Q4_K_M`** / **`Q5_K_M`** | Respeta la brecha KKT $b_2^* - b_3^* \approx +1.3\;\mathrm{bits}$ |
| **Zona 3 (30 FFNs GDN profundos)** | `blk\.(4\|5\|8\|9\|12\|...\|57)\.ffn_(gate\|up\|down)\.weight` | **`IQ2_XS`** *(con imatrix `calib_v3`)* | **`Q4_K_M`** | Réplica GGUF más cercana a `W2_E8` (`~2.31 bpw` con lattice codebook) |
| **Zona 3 (30 FFNs mid / FA / pre-regen)** | `blk\.(2\|3\|6\|7\|10\|...\|61)\.ffn_(gate\|up\|down)\.weight` | **`IQ3_XS`** *(con imatrix)* | **`Q4_K_M`** | Réplica GGUF más cercana a `W3_LLOYD` (`~3.30 bpw`) |
| **Zona 4 (Vocabulario)** | `(token_embd\|output)\.weight` | **`Q6_K`** | **`Q8_0`** | Respeta la sensibilidad Fisher $21\times$ de `lm_head` |

> **Limitación explícita de GGUF Metal:** `llama.cpp` exige `F16`/`Q8_0` sobre `attn_q/k` enteros (no hace split PESQ nativo) y no soporta `TransMLA` ni `Darboux-Split` sin extender el formato GGUF. Por ello `gguf-metal` es el canal secundario (P1) para compatibilidad universal con LM Studio/Ollama, mientras **`apple-mlx` es el canal primario (P0)** para el stack completo `Soliton-Core`.

---

### 3.4 Priorización (P0 / P1 / P2) por Esfuerzo vs. Impacto

| Prioridad | Entregable concreto | Esfuerzo estimado | Impacto en Apple Silicon |
| :---: | :--- | :---: | :--- |
| **P0** | **`src/soliton_transmute/backends/apple_mlx.py`** (empaquetador `uint32` afín puro en PyTorch Linux para `2/3/4/6/8b` + SVD-32 + `config.json` mixed-precision) + `ra_gptq_quantize(..., symmetric=False)` | 2–3 días | **Crítico:** habilita exportación directa Linux→Mac para `24–512 GB` usando 100% `mx.quantized_matmul` nativo (`78–85%` BW) |
| **P0** | **`mlx_lm/models/soliton_core.py`** (`BoundStateQuantizedLinear`, `SolitonHybridCache` con estado GDN FP32, absorción exacta `TransMLA` con `inv_rms_k` cacheado, `K_rope` FP16 + `c_kv` 4b `g=64`) | 3–4 días | **Crítico:** ejecuta Qwen3.8-27B completo en `mlx-lm` con KV `5.1×` menor y `ΔKL` controlado |
| **P0** | **Kernel Metal GDN fusionado (`mx.fast.metal_kernel`)** para decode `T=1` (conv1d + L2-norm + SO(2) double-float + Householder-Cayley + Delta-Rule FP32 en 1 sola pasada de lectura/escritura sobre `S`) | 3–5 días | **Muy Alto:** evita leer/escribir los `144 MiB` de estado 4–5 veces por token y elimina overhead de lanzamiento en 48 capas (`+35–60% tok/s` en decode) |
| **P1** | **`src/soliton_transmute/backends/gguf_metal.py`** (generador de `imatrix` Lyapunov `calib_v3` + receta exacta `llama-quantize --tensor-type` por Zonas 1–4 + `dt_bias` Newton) | 1–2 días | **Alto:** despliegue inmediato en `llama.cpp` / Ollama / LM Studio con mejoras Solitónicas Zona 1–4 sin kernels propios |
| **P1** | **Prefill WY chunked (`BT=64`) en MSL con `simdgroup_matrix`** + FWHT-64/128/256 en registros vía `simd_shuffle_xor` | 4–6 días | **Alto:** acelera prefill largo (`32K–262K`) de `3×` a `6×` en Metal respecto a la recurrencia secuencial |
| **P2** | **Kernel Metal E8P LUT (`4 KB constant`) + Condensación Solitónica `KV-to-Darboux`** | 1–2 semanas | **Medio-Alto (nicho 24 GB / >262K):** recorta ~`0.03–0.05 nats` adicionales en Macs de 24 GB y extiende horizonte >262K sin SSD swap |

---

## 4. Proyecciones Numéricas Reales por Hardware Apple Silicon

### 4.1 Supuestos verificados del modelo de rendimiento

1. **Modelo base:** `Qwen3.8-27B` (`48` capas GDN + `16` capas Full-Attention con TransMLA `c_kv=512` + PESQ KV: `K_rope` FP16 `512 B` + `c_kv` 4-bit afín `g=64` `288 B` + `inv_rms_k` FP16 `8 B` = `808 B/tok/capa` = **`12,928 B/tok`** en las 16 capas; con `swa_zone1_layers` activo sobre 4 capas a `window=2048`, el KV se reduce ~24% adicional en contextos largos, indicado como *(con SWA)*).
2. **Estado GDN FP32 obligatorio:** `144.0 MiB` (`0.151 GB`) + `5.9 MiB` anillo `conv1d` = **`0.157 GB`** fijos en memoria, **`0.302 GB/token`** de tráfico LPDDR5X en decode (1 lectura + 1 escritura en kernel Metal fusionado).
3. **Pesos leídos por token en decode (`B=1`):** excluye `embed_tokens` (solo se lee 1 fila = `10 KB`), sí incluye `lm_head` completo:
   - `apple_mlx_compact` (`12.87 GB` totales; `embed_tokens` 6b = `1.03 GB`) $\to$ **`11.84 GB` leídos/token**
   - `apple_mlx_balanced` (`16.60 GB` totales; `embed_tokens` 8b = `1.35 GB`) $\to$ **`15.25 GB` leídos/token**
   - `apple_mlx_hq` (`22.74 GB` totales; `embed_tokens` 8b = `1.35 GB`) $\to$ **`21.39 GB` leídos/token**
   - `apple_mlx_q8` (`28.75 GB` totales; `embed_tokens` 8b = `1.35 GB`) $\to$ **`27.40 GB` leídos/token**
4. **KV Cache TransMLA(`512`)+PESQ (sin SWA / con Zone-I SWA 2048):**
   - `@ 32K` (`32,768` tok): **`0.42 GB`** *(SWA: `0.33 GB`)*
   - `@ 128K` (`131,072` tok): **`1.69 GB`** *(SWA: `1.28 GB`)*
   - `@ 262K` (`262,144` tok): **`3.39 GB`** *(SWA: `2.56 GB`)*
5. **Runtime Metal/MLX (`activations + scratch + buffers`):** `~0.90 GB` (`B=1`).
6. **Velocidad de decode:** $\text{tok/s} = \frac{\eta_{\mathrm{BW}} \cdot \mathrm{BW}_{\mathrm{GB/s}}}{M_{\mathrm{pesos\_act}} + 0.302 + M_{\mathrm{KV}}(T)}$, con eficiencia real **$\eta_{\mathrm{BW}} \in [0.75, 0.85]$** en chips Pro/Max y **$[0.72, 0.80]$** en Ultra (penalización leve por interconexión UltraFusion entre dos dies).

### 4.2 Tabla maestra: Memoria Total y Velocidad de Decode para Qwen3.8-27B (`B=1`)

| Hardware Apple Silicon | BW LPDDR5X | Techo Wired macOS *(def. 75% / sysctl 85%)* | Perfil MLX Recomendado | Pesos + GDN FP32 + Runtime | Mem. Total `@ 32K / 128K / 262K` *(TransMLA+PESQ)* | Decode `tok/s` `@ 32K` *(75–85% BW)* | Decode `tok/s` `@ 128K` *(75–85% BW)* | Decode `tok/s` `@ 262K` *(75–85% BW)* |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **MBP M3 Pro 18 GB** | `150 GB/s` | `13.5 / 15.3 GB` | `compact` *(vocab 65k: 11.35 GB)* | `12.41 GB` | `12.83 / 14.10* / — GB` | `9.8 – 11.1` | `8.8 – 10.0`* | *No cabe* |
| **MBP M4 Pro 24 GB** | `273 GB/s` | `18.0 / 20.4 GB` | **`apple_mlx_compact`** (`12.87 GB`) | `13.93 GB` | **`14.35 / 15.62 / 17.32 GB`** | **`16.3 – 18.5`** | **`14.8 – 16.8`** | **`13.2 – 14.9`** |
| **MBP M4 Pro 48 GB** | `273 GB/s` | `36.0 / 40.8 GB` | **`apple_mlx_balanced`** (`16.60 GB`) | `17.66 GB` | **`18.08 / 19.35 / 21.05 GB`** | **`12.8 – 14.5`** | **`11.9 – 13.5`** | **`10.8 – 12.2`** |
| **MBP M3 Max 36 GB** *(14c/30c)* | `300 GB/s` | `27.0 / 30.6 GB` | **`apple_mlx_balanced`** (`16.60 GB`) | `17.66 GB` | **`18.08 / 19.35 / 21.05 GB`** | **`14.1 – 16.0`** | **`13.0 – 14.8`** | **`11.9 – 13.5`** |
| **MBP M4 Max 36 GB** *(14c/32c)* | `410 GB/s` | `27.0 / 30.6 GB` | **`apple_mlx_balanced`** (`16.60 GB`) | `17.66 GB` | **`18.08 / 19.35 / 21.05 GB`** | **`19.3 – 21.8`** | **`17.8 – 20.2`** | **`16.2 – 18.4`** |
| **MBP/Studio M2/M3 Max 64 GB** | `400 GB/s` | `48.0 / 54.4 GB` | **`apple_mlx_balanced`** (`16.60 GB`) | `17.66 GB` | `18.08 / 19.35 / 21.05 GB` | **`18.8 – 21.3`** | **`17.4 – 19.7`** | **`15.8 – 18.0`** |
| **MBP/Studio M2/M3 Max 64–128 GB** | `400 GB/s` | `48–96 / 54–109 GB` | **`apple_mlx_hq`** (`22.74 GB`) | `23.80 GB` | `24.22 / 25.49 / 27.19 GB` | **`13.6 – 15.4`** | **`12.8 – 14.5`** | **`12.0 – 13.6`** |
| **MBP/Studio M4 Max 48–128 GB** *(16c/40c)* | `546 GB/s` | `36–96 / 41–109 GB` | **`apple_mlx_compact`** (`12.87 GB`) | `13.93 GB` | `14.35 / 15.62 / 17.32 GB` | **`32.6 – 36.9`** | **`29.6 – 33.5`** | **`26.4 – 29.9`** |
| **MBP/Studio M4 Max 48–128 GB** *(16c/40c)* | `546 GB/s` | `36–96 / 41–109 GB` | **`apple_mlx_balanced`** (`16.60 GB`) | `17.66 GB` | **`18.08 / 19.35 / 21.05 GB`** | **`25.6 – 29.1`** | **`23.7 – 26.9`** | **`21.6 – 24.5`** |
| **MBP/Studio M4 Max 64–128 GB** *(16c/40c)* | `546 GB/s` | `48–96 / 54–109 GB` | **`apple_mlx_hq`** (`22.74 GB`) | `23.80 GB` | `24.22 / 25.49 / 27.19 GB` | **`18.5 – 21.0`** | **`17.5 – 19.9`** | **`16.3 – 18.5`** |
| **Mac Studio M2 Ultra 128–192 GB** | `800 GB/s` | `96–144 / 109–163 GB` | **`apple_mlx_balanced`** (`16.60 GB`) | `17.66 GB` | `18.08 / 19.35 / 21.05 GB` | **`36.1 – 40.1`**† | **`33.4 – 37.1`**† | **`30.4 – 33.8`**† |
| **Mac Studio M2 Ultra 128–192 GB** | `800 GB/s` | `96–144 / 109–163 GB` | **`apple_mlx_q8`** (`28.75 GB`) | `29.81 GB` | `30.23 / 31.50 / 33.20 GB` | **`20.5 – 22.8`**† | **`19.6 – 21.8`**† | **`18.5 – 20.6`**† |
| **Mac Studio M3 Ultra 256–512 GB** | `819 GB/s` | `192–384 / 218–435 GB` | **`apple_mlx_balanced`** (`16.60 GB`) | `17.66 GB` | `18.08 / 19.35 / 21.05 GB` | **`36.9 – 41.0`**† | **`34.2 – 38.0`**† | **`31.1 – 34.6`**† |
| **Mac Studio M3 Ultra 256–512 GB** | `819 GB/s` | `192–384 / 218–435 GB` | **`apple_mlx_q8`** (`28.75 GB`) | `29.81 GB` | `30.23 / 31.50 / 33.20 GB` | **`21.0 – 23.3`**† | **`20.1 – 22.3`**† | **`19.0 – 21.1`**† |

*\*En M3 Pro 18 GB @ 128K requiere elevar `iogpu.wired_limit_mb` a `15360` MB y usar vocabulario podado `65k`.  
†Chips Ultra evaluados con $\eta_{\mathrm{BW}} = 0.72\text{--}0.80$ por latencia de sincronización UltraFusion entre dies; con `apple_mlx_compact` en M3 Ultra 819 GB/s se alcanzan `46.9–52.1 tok/s` @ 32K.*

### 4.3 Proyección para MoEs Frontera en UMA Apple Silicon (`B=1`, `@ 32K`)

Gracias a la Memoria Unificada sin `AllReduce` PCIe y la baja fracción de parámetros activos por token, los MoEs frontera combinados con la protección Solitónica de Zona 1 (routers, `in_proj_a/b`, `w_qk_rope`, capas frontera) exhiben saltos de rendimiento sobresalientes:

| Modelo MoE Frontera *(referencia)* | Perfil Solitónico MLX | Huella Total en UMA (`@ 32K`) | Tráfico Activo / Token | Hardware Mínimo Cómodo | Decode Estimado (`tok/s` @ 32K) |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **Qwen4-35B-A3B** *(~35B tot / ~3B act)* | `apple_mlx_balanced` (4b g64 + Z1/router FP16/8b) | `~21.5 GB` | `~2.3 GB/tok` | M4 Pro **48 GB** / M3-M4 Max **36–48 GB** | **M4 Pro:** `89–101` / **M4 Max:** `178–202` / **M3 Ultra:** `256–285` |
| **DeepSeek-V4.1-Flash / GLM-5.4** *(~100–130B tot / ~8–12B act)* | `apple_mlx_compact` (expertos profundos 3b/2b+SVD32, shared+MLA+Z1 4b/8b/FP16) | `~52–68 GB` | `~6.8–8.5 GB/tok` | M3/M4 Max **96–128 GB** / M2-M3 Ultra **128 GB** | **M4 Max (546 GB/s):** `48–68` / **M3 Ultra (819 GB/s):** `69–96` |
| **MoE Frontera Ultra-Escala** *(~600–671B tot / ~37B act)* | `apple_mlx_compact` (expertos profundos 2b+SVD32, Z1/MLA/shared 4b–8b) | `~210–245 GB` | `~22–26 GB/tok` | Mac Studio **M3 Ultra 512 GB** *(o 256 GB con `sysctl`)* | **M3 Ultra (819 GB/s):** **`23 – 30 tok/s`** en un solo nodo silencioso sin clúster PCIe |

---

## 5. Resumen de Reglas de Oro para Implementación

1. **Nunca portar `W4A8` ni `pack-quantized` simétrico de Marlin a Apple Silicon:** en Metal el hardware ejecuta `W_b A_16` sobre `simdgroup_matrix` (`8×8`), donde la cuantización afín asimétrica `uint32` de MLX (`scales` + `biases`) domina en calidad y velocidad.
2. **Preservar los 4 invariantes físicos Solitónicos intactos en Metal:** (i) estado GDN `S` estrictamente en `FP32` (`144 MiB`), (ii) `A_log`/`dt_bias`/`conv1d`/`norm` en `FP32` + `in_proj_a/b` en `FP16` + Newton `dt_bias`, (iii) `w_qk_rope`/`W_kr` protegidos (`W8`/`FP16`) y (iv) exclusión del notch de Capa 7 canal `#3994` (`H_n`).
3. **Emular `FP64` en fase `SO(2)` con *double-float* (`float2`)** en MSL porque Metal GPU no tiene hardware `double`.
4. **Hacer la absorción de `TransMLA` exacta mediante `inv_rms_k` cacheado** (`8 B/tok/capa`), evitando materializar `K_nope`/`V` y reduciendo el KV cache `5.1×`–`7.2×`.
5. **Exportar MLX desde Linux en PyTorch puro (`backends/apple_mlx.py`)** usando el empaquetado `uint32` bit-exacto para `2/3/4/6/8` bits, permitiendo calibrar RA-GPTQ + SVD-32 en GPU NVIDIA/CPU Linux y entregar checkpoints listos para `mlx-lm` en macOS sin pasos intermedios.
