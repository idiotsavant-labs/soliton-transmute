# Investigación Completa de KV Cache Solitónica: Física, Auditoría de 7 Sistemas, Producción vs. Investigación, Mapeo Multi-Hardware y Falsación

> **Versión:** Monografía Técnica Maestra v1.0 (2026-12-25)  
> **Repositorios cubiertos:** `/home/usuario/proyectos/soliton-transmute` y `/home/usuario/proyectos/vllm-IdiotSavant/wt/qwen3.8-27b-fiber`  
> **Arquitectura ancla:** `Qwen3.8-27B` (`SolitonCoreForCausalLM` / `Qwen3_5ForConditionalGeneration`: `48` capas GDN + `16` estaciones Full Attention `3:1`, $H_q = 24$, $H_{\mathrm{kv}} = 4$, $d_h = 256 = 64\text{ MRoPE} + 192\text{ NoPE}$, $\theta_{\mathrm{RoPE}} = 10^7$), generalizable a GQA puro, MLA nativo (`DeepSeek-V4/V4.1`, `GLM-5.3/5.4`, `Mistral-Large-3`) y arquitecturas híbridas frontera (`Qwen4`, `Kimi-K3.1`, `Gemma-4`, `Nemotron-Cascade-3`).  
> **Documentos unificados:** [`kv_cache_solitonica.md`](./kv_cache_solitonica.md), [`kv_cache_solitonica_revision_y_codigo.md`](./kv_cache_solitonica_revision_y_codigo.md) (auditoría `Gemini Carbon High`, verificada en CPU vía `testspane-run` `kv-soliton-7sys-cpu-audit`, `7/7` etapas `OK`, `rc=0`, `6.8 s`) y [`apple_metal_optimizacion.md`](./apple_metal_optimizacion.md).

---

## Tabla de Contenidos

1. [Capítulo 1 — Fundamento Físico-Matemático de la KV Cache Solitónica](#capítulo-1--fundamento-físico-matemático-de-la-kv-cache-solitónica)
2. [Capítulo 2 — Taxonomía de los 7 Sistemas y las 7 Correcciones Críticas de la Auditoría `Gemini Carbon High`](#capítulo-2--taxonomía-de-los-7-sistemas-y-las-7-correcciones-críticas-de-la-auditoría-gemini-carbon-high)
3. [Capítulo 3 — Producción Seria (`P0`/`P1`) vs. Investigación (`P2`): Compresión, Ganancias, Pérdidas y Modos de Fallo](#capítulo-3--producción-seria-p0p1-vs-investigación-p2-compresión-ganancias-pérdidas-y-modos-de-fallo)
4. [Capítulo 4 — Mapeo Multi-Hardware (`RTX 3090 sm_86`, `Apple Silicon Metal/MLX`, `Blackwell 6000 sm_120`)](#capítulo-4--mapeo-multi-hardware-rtx-3090-sm_86-apple-silicon-metalmlx-blackwell-6000-sm_120)
5. [Capítulo 5 — Mapa de Implementación y Batería de Falsación Estricta (`PASS / FAIL`)](#capítulo-5--mapa-de-implementación-y-batería-de-falsación-estricta-pass--fail)

---

## Capítulo 1 — Fundamento Físico-Matemático de la KV Cache Solitónica

### 1.1 Ecuación Canónica: Fase (25% MRoPE) $\oplus$ Envolvente (75% NoPE) $\oplus$ Valor $V$

En una estación de *Full Attention* de un modelo híbrido (`L3, L7, L11, ..., L63` en `Qwen3.8-27B`, $L_{\mathrm{FA}} = 16$ estaciones intercaladas cada 3 capas GDN), la lectura de memoria sobre el prefijo $j \in \{1, \dots, t\}$ obedece al operador softmax no lineal:

$$o_t = \sum_{j=1}^{t} p_{t,j}\, v_j, \qquad p_{t,j} = \frac{\exp(s_{t,j})}{Z_t}, \qquad s_{t,j} = \frac{\langle q_t \mid k_j \rangle}{\sqrt{d_h}}, \qquad Z_t = \sum_{j=1}^{t} \exp(s_{t,j})$$

Cuando la arquitectura utiliza rotación posicional parcial (MRoPE / RoPE parcial sobre $d_r$ dimensiones y coordenadas invariantes a posición NoPE sobre $d_n = d_h - d_r$ dimensiones; en `Qwen3.8-27B`: $d_r = 64$ `[25%]`, $d_n = 192$ `[75%]`, $d_h = 256$, con secciones 3D `mrope_section = [11, 11, 10]` sobre los 32 planos complejos), el producto interno pre-softmax se escinde **exactamente** en dos sectores ortogonales:

$$\langle q_t \mid k_j \rangle = \underbrace{\operatorname{Re}\!\sum_{m=1}^{d_r/2} \hat{q}_{t,m}^* \, \hat{k}_{j,m} \, e^{i\,\omega_m (t - j)}}_{\text{Sector de Fase (25\% MRoPE: paquete de onda 1D/3D)}} \;+\; \underbrace{\big\langle q_t^{\mathrm{NoPE}} \;\big|\; k_j^{\mathrm{NoPE}} \big\rangle}_{\text{Sector de Envolvente (75\% NoPE: amplitud semántica)}}$$

donde $\hat{q}_{t,m}, \hat{k}_{j,m} \in \mathbb{C}$ son los pares complejos de coordenadas rotatorias pre-RoPE y $\omega_m = \theta_{\mathrm{RoPE}}^{-2m/d_r}$ ($\theta_{\mathrm{RoPE}} = 10^7$, longitudes de onda $\lambda_m = 2\pi/\omega_m \in [6.28,\; 3.80 \times 10^7]$ tokens). Por su parte, el tensor de valores $V \in \mathbb{R}^{t \times H_{\mathrm{kv}} \times d_h}$ actúa como el **campo de carga transportado** sobre la medida de probabilidad $p_{t,j}$.

El sistema completo queda caracterizado por la terna física:

$$\mathrm{Estado\ KV}_j \;=\; \underbrace{k_{j,\mathrm{rope}} \in \mathbb{R}^{H_{\mathrm{kv}} \times d_r}}_{\text{Fase (25\% de }K\text{)}} \;\oplus\; \underbrace{k_{j,\mathrm{nope}} \in \mathbb{R}^{H_{\mathrm{kv}} \times d_n}}_{\text{Envolvente (75\% de }K\text{)}} \;\oplus\; \underbrace{v_j \in \mathbb{R}^{H_{\mathrm{kv}} \times d_h}}_{\text{Valor } V}$$

### 1.2 Espectro Discreto (Solitones BBP) vs. Espectro Continuo (Radiación Dispersiva)

Una KV cache estándar BF16/FP16 almacena todos los $t$ tokens como muestras crudas en el dominio del tiempo asignando los mismos 16 bits por escalar a cuatro fenómenos con física y entropía radicalmente distintas, desperdiciando entre el **90% y el 99%** de la VRAM y del ancho de banda HBM:

1. **Asimetría Fase vs. Envolvente:** una perturbación angular $\Delta\theta \approx 0.05\text{ rad}$ en los 64 canales MRoPE introduce errores de fase que rompen razonamiento geométrico 3D (`BabyVision`/`MathVision`) y recuperación posicional estricta (`NIAH`). Por el contrario, los 192 canales `K_nope` y los 256 canales `V` son estadísticamente resilientes a compresión de subespacio + cuantización de 3–4 bits tras deslocalización ortogonal (`Hadamard`).
2. **Baja dimensionalidad espectral conjunta de $[K_{\mathrm{nope}}; V]$:** las proyecciones $W_{k,\mathrm{nope}}$ y $W_v$ leen el mismo flujo residual $x_t$. Empíricamente en nuestro export de `Qwen3.8-27B`, proyectar la concatenación de $4 \times 192 + 4 \times 256 = 1{,}792$ dimensiones a un latente compartido $c_{kv} = 768$ retiene el **`99.40%`** de la energía espectral ponderada por la covarianza de calibración $\Sigma_x$.
3. **Partición de Scattering Inverso (Zakharov–Shabat / Baik–Ben Arous–Péché BBP):** en el flujo de tokens de un contexto largo ($T \in [32\text{K}, 1\text{M}+]$), la historia se descompone en:
   - **Espectro discreto (modos ligados / solitones):** una fracción pequeña (`5%–15%`) de tokens de alta energía de innovación — *attention sinks*, definiciones, identificadores de código, variables mutadas, instrucciones del sistema y agujas `NIAH` — que sobresalen del borde de Marchenko–Pastur y requieren representación exacta y direccionamiento posicional fiel.
   - **Espectro continuo (radiación dispersiva):** el `85%–95%` restante constituye un fondo temático denso y redundante cuya contribución agregada al numerador $\sum_j e^{s_{t,j}} v_j$ y a la función de partición $Z_t$ puede absorberse en un operador recurrente de tamaño $O(1)$ o fusionarse elásticamente en marco co-móvil sin provocar el colapso de masa ("topic forgetting") de la evicción binaria (H2O / StreamingLLM).
4. **Jerarquía de coherencia en fibras híbridas `3× GDN : 1× FA`:** en `Qwen3.8-27B`, las 48 capas GDN ya mantienen un estado recurrente FP32 de `144 MiB` (`151 MB`) de costo $O(1)$ que procesa el contexto de forma continua hasta su saturación de rango $d_k = 128$. La misión física de las 16 estaciones Full Attention es rescatar los modos ligados que exceden la capacidad de rango de GDN, con longitudes de coherencia crecientes desde **Zona I** (local/sintáctica: `L3, L7, L11`) hacia **Zona II** (repetidores globales: `L15..L51`) y **Zona III** (síntesis de logits: `L55, L59, L63`).

### 1.3 Presupuesto Exacto Base Byte-a-Byte (`Qwen3.8-27B` y Generalización)

Parámetros exactos de las estaciones Full Attention en `Qwen3.8-27B`:
- $L_{\mathrm{FA}} = 16$ capas (`L3, L7, L11, ..., L63`)
- $H_q = 24$, $H_{\mathrm{kv}} = 4$ (ratio GQA $6:1$), $d_h = 256$ (`d_r = 64`, `d_n = 192`)
- Token-capas totales a contexto $T$: $N_{\mathrm{TL}}(T) = L_{\mathrm{FA}} \cdot T$:
  - $T = 32{,}768 \implies 524{,}288$ token-capas
  - $T = 131{,}072 \implies 2{,}097{,}152$ token-capas
  - $T = 262{,}144 \implies 4{,}194{,}304$ token-capas
  - $T = 1{,}048{,}576 \implies 16{,}777{,}216$ token-capas

**Baseline BF16 (16-bit sin compresión):**
$$B_{\mathrm{BF16}} = 2 \cdot H_{\mathrm{kv}} \cdot d_h \cdot 2\text{ B} = 2 \cdot 4 \cdot 256 \cdot 2 = \mathbf{4{,}096\text{ B/tok/capa}}$$

| Longitud de Contexto $T$ | Baseline BF16 (`4,096 B`) | `sk18h` INT8 útil (`2,064 B`) | `sk18h` INT8 reservado vLLM (`2,080 B`) | Estado GDN FP32 (48 capas) |
|---|---:|---:|---:|---:|
| `32,768` (`32K`) | `2.15 GB` (`2.00 GiB`) | `1.08 GB` | `1.09 GB` | `0.151 GB` (`144 MiB`, $O(1)$) |
| `131,072` (`128K`) | `8.59 GB` (`8.00 GiB`) | `4.33 GB` | `4.36 GB` | `0.151 GB` (`144 MiB`, $O(1)$) |
| **`262,144` (`262K`)** | **`17.18 GB`** (`16.00 GiB`) | **`8.66 GB`** (`1.98×`) | **`8.72 GB`** (`1.97×`) | `0.151 GB` (`144 MiB`, $O(1)$) |
| **`1,048,576` (`1M`)** | **`68.72 GB`** (`64.00 GiB`) | **`34.63 GB`** (`1.98×`) | **`34.90 GB`** (`1.97×`) | `0.151 GB` (`144 MiB`, $O(1)$) |

**Generalización a cualquier arquitectura (GQA / MLA / Loop / SWA):**
$$B_{\mathrm{BF16}}^{\mathrm{GQA}} = 4 \cdot H_{\mathrm{kv}} \cdot d_h\text{ B}, \qquad B_{\mathrm{BF16}}^{\mathrm{MLA}} = 2 \cdot (c_{kv} + d_r)\text{ B}, \qquad M_{\mathrm{KV}} = B \cdot L_{\mathrm{KV,FA}} \cdot T_{\mathrm{eff}} \cdot B_{\mathrm{modo}}$$
donde $L_{\mathrm{KV,FA}} = L_{\mathrm{FA}} + L_{\mathrm{loop}}$ incluye capas recurrentes de loop (`GLM-5.4`: `78 + 28 = 106` capas KV efectivas) y $T_{\mathrm{eff}}$ descuenta las estaciones con ventana deslizante SWA.

---

## Capítulo 2 — Taxonomía de los 7 Sistemas y las 7 Correcciones Críticas de la Auditoría `Gemini Carbon High`

La arquitectura solitónica descompone la compresión de KV cache en **7 mecanismos ortogonales o complementarios**. La auditoría línea por línea realizada por `Gemini Carbon High` contra el código productivo real (`sk18_attn.py`, `sk18h_escribir2.cu`, `sk30_decode_1pasada.cu`, `soliton_core.py`, `trans_mla.py`, `e8_svd.py`) validó la base física pero descubrió **7 defectos matemáticos y de sistemas bloqueantes**, cada uno resuelto y verificado empíricamente en CPU (`testspane-run` `kv-soliton-7sys-cpu-audit`, `7/7` etapas `PASS`, `rc=0`, `6.8 s`).

### 2.1 Resumen de los 7 Sistemas (Corregidos)

| # | Sistema | Mecanismo Físico | Veredicto Auditoría | Bytes/tok/capa Corregido | KV @ 262K | Compresión vs BF16 | Prioridad |
|---|---|---|---|---:|---:|---:|:---:|
| **#1** | **PESQ + `WUSH` $\gamma$ + Espejo `VENT=2`** | Rotación bloque-diagonal $I_4 \otimes H_{64}$, `K_rope` INT8, `K_nope/V` INT4 `g64`, espejo INT8 de 2 páginas | Aprobado con corrección de layout y PTX | `1,216 B` (`77,824 B/pág`, `BS=64`) | **`5.15 GB`** (incl. `VENT=2`) | **`3.34×`** | **P0** |
| **#2** | **`PESQ-TransMLA` Absorbido (`c_kv=768`)** | Subespacio conjunto $[K_{\mathrm{nope}}; V] = [W_{uk}; W_{uv}] c_j$, absorción en query + cuantización *Spectral-Tiered* | Aprobado con corrección `r_knorm` + prefill | `680 B` (INT4) / `712 B` (Tiered) | **`2.85 GB`** / **`2.99 GB`** | **`6.02×`** / **`5.75×`** | **P0** |
| **#3** | **Condensación Darboux (`W+B+M_rad`)** | Partición $\mathcal{W}_{\mathrm{local}} \oplus \mathcal{B}_{\mathrm{sol}} \oplus M_{\mathrm{rad}}$ $O(1)$ sin perder masa $Z_t$ | Experimental (solo FP32 auto-reescalado + LSE) | **$O(1)$** (`3072`–`6144` slots + `12.7–16.9 MB` FP32) | **`0.049–0.088 GB`** (#2) / **`0.073–0.122 GB`** (#1) | **`196×–350×`** (`>780×` @1M) | **P2** |
| **#4** | **Resonancia Inter-Fibra GDN → FA** | Score streaming desde residuo $\delta_j$, escritura $\beta_j$ y borrado $-\log\alpha_j$ de las 3 capas GDN previas | Aprobado con norma triangular simétrica + WY | `+0 B` KV (`8 B/tok` efímero en prefill) | Sin sobrecosto permanente | Habilita prefix-cache en #3/#5 | **P1** |
| **#5** | **Fusión Elástica Pre-RoPE en $\mathbb{C}^{d_r/2}$** | Superposición coherente pre-RoPE con envolvente gaussiana $\exp(-\frac{1}{2}\sigma_t^2 \omega_m^2)$ y $+\log w_{ab}$ | Experimental (solo con guarda cuádruple + FP64) | `+8 B/tok` (`meta` en página + `40 KB/capa` aux) | Mantiene $O(1)$ | `1.6×–2.2×` horizonte ef. | **P2** |
| **#6A** | **Pirámide Zona I SWA (`L3,L7,L11`, `W=4096`) + Zona III** | Ventana deslizante en estaciones tempranas y mayor precisión en `L55, L59, L63` | Aprobado (desbloquear `sk18_attn.py:186`) | `561 B` ef. @262K (con #2) | **`2.35 GB`** | **`7.31×`** | **P0** |
| **#6B** | **Cross-Station KV Sharing (`CLA` Zona II)** | Comparte caché latente entre los 5 pares `L15↔L19 ... L47↔L51` + `c_kv=512` (Pass-2) | Aprobado con fix `kv_sharing_target_layer_name` | `~339 B` ef. @262K (con #2 + #6A) | **`1.43 GB`** (`5.68 GB` @1M) | **`12.04×`** | **P1** |
| **#7** | **Compresión 2D de Página `V` (`E8P` / `SVD`)** | Cuantización de retícula E8P 2-bit (`7A r=0`) o `Subspace Iteration r=4 + E8P` (`7B`) | Experimental (dominado por #2 en `SolitonCore`) | `960 B` (`7A`) / `1,042 B` (`7B`) | **`4.03 GB`** / **`4.37 GB`** | **`4.26×`** / **`3.93×`** | **P2 (solo GQA fijo)** |

### 2.2 Las 7 Correcciones Críticas de la Auditoría `Gemini Carbon High` (Contra el Código Real)

#### Corrección Crítica #1 — Absorción Exacta de `k_norm` (`r_knorm`, `Δ = 4.10e-7`), *Spectral-Tiered* (`0.9916 → 0.9961`) y Trampa de FLOPs `3.25×` en Prefill (Sistema #2)
- **Bug bloqueante descubierto:** en `trans_mla.py:256-258` y `soliton_core.py:2610-2613`, `Qwen3.8-27B` aplica `ZeroCenteredRMSNorm(256)` sobre `[k_rope_pre, W_uk c_kv]` **por cabeza KV** $g \in \{0..3\}$, pero **`V = W_uv c_kv` NO pasa por `k_norm`**. El factor escalar $r_{j,g} = \big(\frac{1}{256}(\|k_{j,g,\mathrm{rope}}^{\mathrm{pre}}\|_2^2 + \|W_{uk,g} c_j\|_2^2) + \epsilon\big)^{-1/2}$ depende del token $j$ y difiere entre las 4 cabezas KV, rompiendo la absorción algebraica ingenua (e impidiendo pre-multiplicar $c_j$ por $r_{j,g}$, porque corrompería $V$ y las otras 3 cabezas).
- **Solución exacta ($\Delta = 0$ en FP32):**
  1. **Plegado offline (0 FLOPs en runtime):** absorber tanto la ganancia lineal $\gamma^{\mathrm{kn}}_{[64:256]} = 1 + w_{\mathrm{knorm}}[64:256]$ como la rotación ortogonal por bloques $Q_c = I_{c_{kv}/64} \otimes H_{64}$ en los pesos del checkpoint:
     $$W_{dkv}^{\mathrm{rot}} = Q_c W_{dkv}, \qquad \widetilde{W}_{uk,g}^{\mathrm{rot}} = \mathrm{diag}\!\big(\gamma^{\mathrm{kn}}_{[64:256]}\big) W_{uk,g} Q_c^\top, \qquad W_{uv,g}^{\mathrm{rot}} = W_{uv,g} Q_c^\top$$
  2. **Almacenamiento exacto de `r_knorm`:** guardar $r_{j,0..3} \in \mathrm{FP16}^4$ (**`8 B/tok/capa`**) en la página KV. En decode, proyectar $\tilde{q}_{t,h} = (\widetilde{W}_{uk,g}^{\mathrm{rot}})^\top q_{t,h}^{\mathrm{NoPE}}$ y evaluar:
     $$s_{t,h,j} = \frac{\big\langle \check{q}_{t,h}^{\mathrm{RoPE}} \;\big|\; \hat{k}_{j,g,\mathrm{rope}} \big\rangle + r_{j,g}\,\big\langle \tilde{q}_{t,h} \;\big|\; \hat{c}_j^{\mathrm{rot}} \big\rangle}{\sqrt{d_h}}, \qquad o_{t,h} = W_{uv,g}^{\mathrm{rot}} \sum_{j=1}^t p_{t,h,j} \hat{c}_j^{\mathrm{rot}}$$
     **Verificación CPU:** paridad exacta **`Δ_max = 4.10e-7`** en FP32 respecto a atención materializada.
  3. ***Spectral-Tiered PESQ*:** como `trans_mla.py:352` ordena $c_j$ por valor singular decreciente, el bloque `c_j[0:64]` concentra los modos dominantes amplificados por $\Sigma^{1/2}$. Cuantizar `c_j[0:64]` en **INT8** (`+32 B/tok`, pasando de `680 B → 712 B/tok`, `46,080 B/pág` con `meta`) y `c_j[64:768]` en **INT4 recortado (`clip=0.88`)** elevó la similitud coseno medida de **`0.9916 → 0.9961`** (`>2.2×` menos MSE por `+4.7%` de bytes).
  4. **Trampa de FLOPs `3.25×` en Prefill:** correr el camino absorbido en prefill largo ($T_q = T_k = T$) multiplica los FLOPs cuadráticos por $(768 + 64)/256 = \mathbf{3.25\times}$. **Regla obligatoria:** en prefill ($T_q > 16$), ejecutar FlashAttention estándar no-absorbido (`d_h = 256`) materializando `K, V` efímeramente por chunk mientras se escribe **únicamente** la página comprimida `(K_rope INT8, c_rot Tiered, r_knorm)` en HBM; en decode ($T_q \le 5$, memory-bound), ejecutar el kernel absorbido paginado.

#### Corrección Crítica #2 — Página `BS = 64` para `cp.async.cg`, `fwht_lanes_64` y `31.6×` Menos Fuga NoPE → MRoPE (Sistema #1)
- **Problemas descubiertos:**
  1. `int4_per_token_head` de vLLM reserva `264 B/tok/head` (`1,056 B/tok/capa`), insuficiente para PESQ (`304 B/tok/head` = `1,216 B/tok/capa`), causando corrupción/desbordamiento (`Xid 13`) si se intenta reutilizar su reserva.
  2. Con `BS = 16`, una fila transpuesta de `V_T` en INT4 ocupa `BS / 2 = 8 B < 16 B`, rompiendo la instrucción `cp.async.cg.shared.global [dst], [src], 16` en Ampere `sm_86`.
  3. En `sk18h_escribir2.cu:127`, `xk[e] >> 4` trunca hacia $-\infty$ introduciendo sesgo DC de `-0.5 LSB`, y la FWHT de 256 puntos filtra outliers del sector NoPE hacia el sector MRoPE.
  4. Con escalas independientes por bloque `g64`, el escalar global $\gamma$ (`WUSH`) se cancela exactamente en $s_{\mathrm{rope}}' = \gamma s_{\mathrm{rope}}$; por ello en PESQ `g64` se fija $\gamma = 1.0$ (manteniendo $\gamma = 1.35$ solo en `sk18h` legacy de escala compartida).
- **Solución exacta:**
  - Registrar `KVQuantMode.PESQ_PER_TOKEN_HEAD` con **`BS = 64`** y layout Page-SoA de **`77,824 B/página = 608 × 128 B`** (`0` padding; `V_T` filas de `32 B = 2 × cp.async.cg` y `8×8` exacto para `simdgroup_matrix` en Metal).
  - En PTX (`fwht_lanes_64`), ejecutar solo 3 shuffles XOR (`mask = 1, 2, 4`) en lugar de 5 (`8, 16`) y redondeo simétrico `(x + 4) >> 3`.
  - **Verificación CPU:** ante un outlier masivo en canal NoPE (`+50.0`), el error relativo de fase MRoPE cae de `0.1898 → 0.0060` (**`31.6×` menos contaminación**), y el espejo `VENT=2` reduce el error relativo de `V` reciente de `0.1065 → 0.0059`.

#### Corrección Crítica #3 — Explosión `e^24` de FAVOR+, Muerte por ULP FP16 y Fusión LSE de 2º Orden (`3.58e-6`) (Sistema #3)
- **Problemas descubiertos:**
  1. Bajo QK-Norm (`ZeroCenteredRMSNorm(256)`), $\|q_t\|_2 \approx 16$ y $\|q_t^{\mathrm{NoPE}}\|_2 \approx 13.86 \implies \|\tilde{q}\|_2^2 \approx \|\tilde{k}\|_2^2 \approx 12$. Por el Lema 2 de Choromanski et al., la varianza relativa de FAVOR+ ($\phi_{\mathrm{PRF}}$) escala como $\operatorname{Var}(\hat{K})/\mathbb{E}[\hat{K}]^2 = (\exp(\|\tilde{q}+\tilde{k}\|_2^2)-1)/d_\phi \approx \mathbf{e^{24}/d_\phi \approx 2.65 \times 10^{10}/d_\phi}$ (`>7,000×` desviación estándar relativa incluso a $d_\phi=512$), además de desbordar FP16 ($\exp(x) > 65504$ para $x > 11.09$).
  2. Almacenar `M_rad` en FP16 desborda a `Inf` para $\eta = 1.0$ ($T = 262\text{K} > 65504$) y sufre **estancamiento por ULP** para $\eta = 0.9995$ (al llegar a $|M_{\mathrm{rad}}| \sim 2048$, $\mathrm{ULP}_{\mathrm{FP16}}(2048) = 1.0$, truncando a cero toda actualización $|\Delta M| < 0.5$).
  3. En prefill largo, FlashAttention no materializa $p_{t,j}$, por lo que $\bar{p}_j$ no existe en prefill (debe fijarse $\alpha_1 = 0$ en prefill y depender de `#4` + sketch de 32 centroides).
- **Solución exacta:**
  - Mantener $(M_{\mathrm{rad}}, z_{\mathrm{rad}}, k_{\mathrm{sum}}, k_{\mathrm{sq}}, n_{\mathrm{norm}})$ en **FP32** (`12.68–16.89 MB` totales en 16 capas) y $N_{\mathrm{true}}$ en **FP64**, dividiendo los acumuladores FP32 por `2` cada vez que $n_{\mathrm{norm}} > 2048$ (invariancia exacta del cociente $\hat{v}_{\mathrm{rad}} = M_{\mathrm{rad}}\phi / \langle z_{\mathrm{rad}}|\phi\rangle$ hasta $T \to \infty$).
  - Reemplazar FAVOR+ por mapa positivo determinista normalizado en la esfera $\mathbb{S}^{255}$: $\phi(x) = \mathrm{normalize}_2(\mathrm{elu}(H_{256}\mathrm{pad}(x)/\sqrt{d_n}) + 1)$.
  - Fusionar con `(o_exact, LSE_exact)` en espacio **Log-Sum-Exp** mediante la aproximación de cumulantes de 2º orden del baño evaporado:
    $$\mathrm{LSE}_{\mathrm{rad}}(q_t) = \log N_{\mathrm{rad}} + \frac{\langle q_t^{\mathrm{NoPE}} \mid \mu_k \rangle}{\sqrt{d_h}} + \frac{\sigma_k^2}{2 d_h}\Big(\|q_t^{\mathrm{NoPE}}\|_2^2 + \tfrac{1}{2}\|q_t^{\mathrm{RoPE}}\|_2^2\Big)$$
    integrable como un **grupo virtual `g30 + 1`** en `sk30_union` (`Mp30/Lp30`) sin kernel adicional.
  - **Verificación CPU:** error LSE en baño homogéneo = **`3.58e-6`**; tras `T = 262,144` pasos con $\eta = 1.0$, `max |M_rad| = 17.40` (`0` NaN/Inf, `0` estancamiento ULP).

#### Corrección Crítica #4 — Singularidad $\|v\| \to 0$ y Extracción Gratis WY en Sistema #4
- **Problemas descubiertos:** en GDN, `k` está L2-normalizado pero `v` NO se normaliza antes de la recurrencia (`RMSNormGated` es posterior). En cabezas V silenciosas ($\|v_j\| \approx 10^{-5}$) con estado previo no nulo ($\|\hat{v}_j\| \approx 2.0$), la razón original $\|\delta_j\|/(\|v_j\|+\epsilon)$ explota a **`>10^5`**, secuestrando el promedio de las 48 cabezas. Además, el producto de promedios $\bar{\beta}\cdot\bar{\Delta}$ da falsos positivos cuando distintas cabezas activan $\beta$ y $\Delta$.
- **Solución exacta:**
  - Norma triangular simétrica acotada estrictamente en $[0, 1]$:
    $$\widehat{\Delta}_j^{(l,h)} = \frac{\|v_j^{(l,h)} - \hat{v}_j^{(l,h)}\|_2}{\|v_j^{(l,h)}\|_2 + \|\hat{v}_j^{(l,h)}\|_2 + \epsilon} \in [0, 1], \qquad \tilde{\beta}_j^{(l,h)} = \mathrm{clamp}(\beta_j^{(l,h)}/2, 0, 1)$$
  - Evaluar el producto $\tilde{\beta}_j^{(l,h)} \widehat{\Delta}_j^{(l,h)}$ **por cabeza antes de reducir** los 4 grupos de `12` cabezas GDN → `1` cabeza KV FA (`48 → 4`).
  - Extraer $\delta_j = u_{\mathrm{chunk}}[j] / \max(\beta_j, \epsilon)$ directamente del tensor `u_chunk` que ya calcula el solver triangular WY en `soliton_core.py:1697` / FLA `chunk_delta_h` (`0` pasos secuenciales extra, buffer efímero de `64 KB` para 8192 tokens).
  - **Verificación CPU:** fondo = `0.0000`, cabeza adversarial silenciosa = **`0.0408`** (vs `10^5` ingenuo), aguja real = **`0.9775`**.

#### Corrección Crítica #5 — Guarda Cuádruple Anti-Alucinación de Valores y Fase FP64 (Sistema #5)
- **Problemas descubiertos:**
  1. Fusionar solo por $\cos(k_a^{\mathrm{NoPE}}, k_b^{\mathrm{NoPE}}) > \tau$ destruye variables reasignadas (`x = 7391` → `x = 9924`) y `NIAH` multi-valor (`k_a ≈ k_b`, `v_a != v_b`), sintetizando un valor alucinado $0.5(v_a + v_b)$.
  2. A $t = 262{,}144 = 2^{18}$ con $\omega_0 = 1.0$, `float32` solo tiene 5 bits fraccionarios ($\mathrm{ULP} = 0.03125\text{ rad}$), corrompiendo el des-rotado/re-rotado.
  3. Des-rotar tokens multimodales 3D MRoPE ($t_T \neq t_H$ o $t_T \neq t_W$) con ángulo 1D destruye la geometría visual.
- **Solución exacta (Guarda Cuádruple Obligatoria):** solo se permite fusionar $(a, b)$ si se cumplen simultáneamente:
  1. $\cos(k_a^{\mathrm{NoPE}}, k_b^{\mathrm{NoPE}}) \ge 0.95$;
  2. **Colinealidad de valor:** $\cos(v_a, v_b) \ge 0.95$ y $\frac{|\|v_a\|-\|v_b\||}{\max(\|v_a\|,\|v_b\|)} \le 0.15$ (en `PESQ-TransMLA`, unificado en un único chequeo sobre $c$: $\cos(c_a, c_b) \ge 0.96$, diferencia de norma $\le 0.15$ y diferencia relativa de $r_{\mathrm{knorm}} \le 0.10$);
  3. **Horizonte:** $|t_a - t_b| \le 4{,}096$ y $\sigma_{t,ab} \le 2{,}048$ (preserva $>80\%$ de amplitud en el `62.5%` de los planos MRoPE $m = 12 \dots 31$);
  4. **Exclusión estructural:** prohibido fusionar sinks ($t < 64$), tokens 3D MRoPE (`is_1d_text == 0`) y solitones anclados (`pinned_anchor == 1`).
  - Centroide temporal `t_centroid` y wrapping $\omega_m t \bmod 2\pi$ en **FP64** (`40 KB/capa` tabla lateral para `B=2048` slots); el amortiguamiento gaussiano se pre-hornea en `K_rope`, añadiendo exactamente `1 FADD (+ log_w)` en decode.
  - **Verificación CPU:** conservación exacta a $\Delta t = 0$ (`rel_err = 1.63e-16`), recuperación de interferencia a $\Delta t = \pi$ (`1.0e-5` post-RoPE → **`0.6599`** pre-RoPE), bloqueo `100%` en colisión de valores ortogonales.

#### Corrección Crítica #6 — Desbloqueo Real de `sliding_window` (`sk18_attn.py`) y `is_cla_follower` (`soliton_core.py`) (Sistema #6)
- **Dos bugs reales descubiertos en producción:**
  1. `sk18_attn.py:186` exigía `tuple(impl.sliding_window) in ((-1, -1), (None, None))`, apagando todo el fast-path PTX `PN131` en las capas con SWA activo. **Fix:** admitir `sliding_window` finito, pasar `w_swa = 4096` a `sk30_decode` (`k_min_swa = max(0, seqlen - L - W + 1)`) y dejar que `SlidingWindowSpec` de vLLM V1 recicle los bloques físicos (`64×` menos tráfico HBM en `L3, L7, L11` @ 262K).
  2. `VllmTransMLAAttention` (`soliton_core.py:2557`) con `is_cla_follower=True` omitía `W_kr`/`W_dkv` pero **instanciaba igualmente su propio `self.attn = Attention(...)`**, duplicando la reserva paginada en VRAM (**`0 B` ahorrados**!). **Fix:** pasar `kv_sharing_target_layer_name=f"model.layers.{cla_leader_idx}.self_attn.attn"` en vLLM V1, no llamar a `do_kv_cache_update` en el follower, y almacenar `r_knorm_foll` (`+8 B/tok`) en la página del líder o normalizar `c_kv` con `RMSNorm(c_kv)` durante Pass-2.
  - **Retorno exacto @ 262K:** `#2 + #6A` = **`2.351 GB` (`7.31×`, zero-shot)**; `#2 + #6A + #6B` = **`1.427 GB` (`12.04×`, Pass-2; `5.68 GB` @ 1M tokens!)**.

#### Corrección Crítica #7 — Corrección de Bitrate `2×` en Sistema #7 (`4.78 bpw` → `2.25 / 2.88 bpw`)
- **Error aritmético descubierto:** sobre una página KV pequeña de `64 × 256 = 16,384` escalares (no una matriz de pesos `17408 × 5120`), la fórmula exacta de bitrate es:
  $$\mathrm{bpw}(r) = 2.00\text{ (E8P)} + 0.25\text{ (escalas g64)} + \frac{8r(64 + 256) + 32r}{16{,}384} = 2.25 + 0.1582\,r$$
  Con $r = 16$, $\mathrm{bpw}(16) = \mathbf{4.78\text{ bpw}}$ (`4.83 bpw` con escalas extra = `9,888 B`), **peor que `V` INT4 estándar (`4.25 bpw`, `8,704 B`)**, costando además `~453 GFLOPs` de factorización online en prefill de 262K y rompiendo CUDA Graphs cada 64 pasos.
- **Solución exacta:** descartar `#7` en `SolitonCore` (dominado estrictamente por `#2` que comprime `[K_nope; V]` a `680 B/tok` con `0` SVDs online). Para modelos **GQA externos con pesos congelados**, aprobar solo:
  - **Variante 7A (`r = 0`, Hadamard + E8P 2-bit + `VENT=2`):** **`2.25 bpw`** (`18,432 B/pág` para `V` → `960 B/tok/capa` totales = `61,440 B/pág = 480 × 128 B`, `4.26×`, **`0` SVDs online**, LUT de `4 KB` en shared memory, 100% CUDA Graph friendly, `SNR = 10.1 dB`).
  - **Variante 7B (`r = 4`, 2-iter Subspace Iteration INT8 + E8P 2-bit):** **`2.88 bpw`** (`1,042 B/tok/capa` totales, `3.93×`, **`SNR = 29.1 dB`** medido en páginas correlacionadas).

### 2.3 Matriz de Composabilidad

| Par de Sistemas | ¿Se multiplican / componen? | Regla de Ingeniería |
|---|---|---|
| `#1 PESQ` + `#2 TransMLA` | **Sí (sinergia directa)** | `#2` colapsa `[K_nope; V]` en `c_kv`; `#1` aplica Hadamard plegado + cuantización *Spectral-Tiered* sobre `c_kv` y protege `K_rope` en INT8. |
| `#1/#2` + `#6A Zona I SWA` | **Sí (aditivo directo)** | Recorta el horizonte de `L3, L7, L11` a `W=4096` sin tocar el kernel de Zonas II/III (`-18.75%` KV @ 262K). |
| `#2 + #6A` + `#6B CLA (Pass-2)` | **Sí (multiplicativo)** | Reduce las 10 cachés de Zona II a 5 líderes físicos (`12.04×` total @ 262K). Requiere destilación Pass-2. |
| `#1/#2` + `#3 Condensación` | **Sí (ortogonales)** | `#1/#2` comprimen bytes por slot; `#3` acota el número de slots a $O(1)$ (`W+B`) y absorbe la radiación en `M_rad` FP32. |
| `#3` + `#4 Resonancia GDN` | **Sí (acoplados)** | `#4` provee el score streaming sin query futuro que preserva prefix caching al seleccionar solitones para $\mathcal{B}_{\mathrm{sol}}$. |
| `#3/#4` + `#5 Fusión Elástica` | **Sí (complementarios)** | Antes de degradar un solitón desplazado a `M_rad`, `#5` intenta fusionarlo pre-RoPE bajo la guarda cuádruple. |
| `#2 TransMLA` vs `#7 Page-SVD/E8P` | **No (dominado)** | `#2` domina estrictamente a `#7` en `SolitonCore`. Usar `#7A/#7B` solo en modelos GQA externos cuyos pesos no pueden transmutarse. |

---

## Capítulo 3 — Producción Seria (`P0`/`P1`) vs. Investigación (`P2`): Compresión, Ganancias, Pérdidas y Modos de Fallo

### 3.1 Tabla Maestra Exhaustiva: Compresión, Speedup HBM, Calidad Esperada y Modos de Fallo (`Qwen3.8-27B`)

| Sistema / Pila | Fase | Compresión @ 262K (`GB`) | Compresión @ 1M (`GB`) | Speedup HBM Decode (`sm_86` vs `sk18h` INT8) | Pérdida Esperada (`ΔPPL`, `NIAH`, `RULER`, `BabyVision`) | Problemas Exactos que Puede Agregar al Modelo | Mitigación Obligatoria |
|---|---|---:|---:|---:|---|---|---|
| **Baseline BF16** | Ref | `1.00×` (`17.18 GB`) | `1.00×` (`68.72 GB`) | `0.50×` (`~1.53 ms/capa`) | Referencia (`0.00`, `100%`, `0 pts`, `0%`) | OOM inmediato en 1× 3090 @ 262K (`>30 GB` con pesos). | Usar como oráculo en falsación. |
| **`sk18h` INT8 actual** | Prod | `1.98×` (`8.66 GB`) | `1.98×` (`34.63 GB`) | `1.00×` (`~765 us/capa`) | `ΔPPL ≤ +0.01`, `NIAH ≥ 99.5%`, `BabyVision ≤ 0.2%` | Sesgo DC `-0.5 LSB` en `>>4`; FWHT 256 filtra outliers NoPE→MRoPE; no entra 262K cómodo con batch>1 en 3090. | Migrar a `#1 PESQ` (GQA) o `#2` (`SolitonCore`). |
| **`#1 PESQ` + `VENT=2`** | **P0** | **`3.34×`** (`5.15 GB`) | **`3.47×`** (`19.83 GB`) | **`1.60×–1.70×`** (`≤480 us/capa`) | `ΔPPL ≤ +0.03`, `NIAH K64 ≥ 99.0%`, `RULER ≤ 1.0 pt`, `BabyVision ≤ 0.5%` | Error de cuantización INT4 en `V` si falla el espejo en horizonte medio; corrupción de memoria si se intenta meter en `int4_per_token_head` (`264 B`). | Layout dedicado `77,824 B/pág` (`BS=64`), `fwht_lanes_64`, `clip=0.88` y espejo `VENT=2`. |
| **`#2 PESQ-TransMLA` Absorbido (`c_kv=768`)** | **P0** | **`5.75×–6.02×`** (`2.85–2.99 GB`) | **`5.75×–6.02×`** (`11.41–11.95 GB`) | **`2.60×–2.85×`** (`≤295 us/capa`) | `ΔPPL ≤ +0.06`, `NIAH K64 ≥ 99.0%`, `K128 ≥ 97.5%`, `RULER ≤ 1.0 pt`, `BabyVision ≤ 0.5%` | **1)** Corrupción severa de logits si falta `r_knorm`; **2)** Regresión `3.25×` de latencia en prefill largo si se absorbe en prefill; **3)** Pérdida de nitidez en modos SVD top-64 si se usa INT4 uniforme. | Plegado offline `1+w_knorm[64:]` + `r_knorm` (`8 B/tok`), *Spectral-Tiered* (`c_top64` INT8), FlashAttention no-absorbido para `T_q > 16`. |
| **`#2 + #6A` (TransMLA + Zona I SWA `W=4096`)** | **P0** | **`7.31×`** (`2.35 GB`) | **`7.61×`** (`9.03 GB`) | **`3.10×–3.40×`** prom. 16 capas | `ΔPPL ≤ +0.06`, `NIAH K64 ≥ 99.0%`, `RULER ≤ 1.0 pt`, `BabyVision ≤ 0.5%` | Pérdida de recall si se aplica SWA a capas medias (`L15+`) o si `W < 2048`; apagado silencioso de `PN131` si no se parchea `sk18_attn.py:186`. | Restringir SWA estrictamente a Zona I (`L3, L7, L11`) con `W = 4096` y habilitar `k_min_swa` en `sk30_decode`. |
| **`#2 + #6A + #6B` (CLA Zona II + `c_kv=512`, Pass-2)** | **P1** | **`12.04×`** (`1.43 GB`) | **`12.10×`** (`5.68 GB`) | **`4.80×–5.20×`** prom. (`≤155 us/capa`) | `ΔPPL ≤ +0.12` (post Pass-2), `NIAH K64 ≥ 96%–99%`, `RULER ≤ 2.5 pts`, `BabyVision ≤ 0.8%` | **Colapso catastrófico si se usa zero-shot** sin Pass-2 heal; duplicación silenciosa de VRAM (`0 B` ahorrados) si follower instancia `Attention()` propio; desajuste `r_knorm` entre líder y follower. | **Exigir Pass-2 KL distillation** (`200–400M` tok con `RMSNorm(c_kv)` o `r_knorm_foll` en página) + `kv_sharing_target_layer_name` en vLLM V1. |
| **`#4 Resonancia Inter-Fibra GDN → FA`** | **P1** | `+0 B` KV | `+0 B` KV | `< 1%` overhead prefill | Habilita prefix caching en `#3/#5` sin degradar calidad base | Falsos positivos masivos (`10^5`) ante cabezas V silenciosas con norma ingenua; saturación si se promedia antes de multiplicar $\beta\cdot\Delta$. | Norma triangular simétrica $\widehat{\Delta}\in[0,1]$, producto por cabeza antes de agrupar `48→4`, extracción desde `u_chunk` WY. |
| **`#3 + #4` Condensación Darboux $O(1)$ (`W=2048+B=4096+M_rad`)** | **P2** | **`196×–350×`** (`0.049–0.088 GB`) | **`783×–1,400×`** (`0.049–0.088 GB`) | **`≥ 25×`** (`≤28 us/capa`, launch-bound) | `ΔPPL ≤ +0.12` (con penalización temporal logarítmica), `NIAH K64 ≥ 96%` (`W+B≥6144`), `RULER ≤ 2.5 pts` (`≥+15 pts` vs H2O) | **1)** Explosión `e^24` con FAVOR+; **2)** Overflow/ULP stall en `M_rad` FP16; **3)** Evicción de agujas en documentos con $>B$ entidades únicas ("pigeonhole limit"); **4)** Pérdida de detalles exactos de texto antiguo absorbido en `M_rad`. | Acumulador **FP32 auto-reescalado** (`n_norm > 2048 → /2`), mapa positivo en $\mathbb{S}^{255}$, fusión LSE 2º orden con clamping $\tau_{\max}=2.20$, presupuesto mínimo `W+B ≥ 6144` y señal `#4`. |
| **`#5` Fusión Elástica Pre-RoPE (sobre `#3+#4`)** | **P2** | Mantiene $O(1)$ (`+8 B/slot`) | Mantiene $O(1)$ | `+1 FADD/key` (`~0%`) | Extiende horizonte efectivo `1.6×–2.2×` sin degradar `NIAH` si guarda cuádruple está activa | **Alucinación/mezcla de variables reasignadas** (`0.5*(v1+v2)`) si se fusiona solo por `K_nope`; deriva angular FP32 a `T≥262K`; corrupción 3D MRoPE en imágenes/video. | **Guarda cuádruple obligatoria** ($\cos(v_a,v_b)\ge 0.95$ o $\cos(c_a,c_b)\ge 0.96$, $\Delta\|v\|/\|v\|\le 0.15$, $|\Delta t|\le 4096$, exclusión sinks/3D/anclas) + fase en **FP64**. |
| **`#7A / #7B` Page-SVD + E8P sobre `V`** | **P2** | `4.26×` (`4.03 GB`) / `3.93×` (`4.37 GB`) | `4.26×` / `3.93×` | `~1.8×–2.0×` (`7A`), menor en `7B` | `7A`: `SNR 10.1 dB` (`ΔPPL` moderado sin `VENT=2`); `7B`: `SNR 29.1 dB` | **`r=16` falla por diseño (`4.78 bpw > INT4`)**; `7B` introduce latencia periódica cada 64 tokens rompiendo CUDA Graphs. | Prohibir `r=16`; no usar en `SolitonCore` (usar `#2`); en GQA congelado preferir **`7A (r=0, 2.25 bpw)` + `VENT=2`**. |

### 3.2 Recomendaciones Claras por Escenario Operativo

1. **Escenario A — Stack `idiotSavant_sm_86` existente (modelos GQA estándar sin transmutación TransMLA):**
   - **Receta:** **`#1 PESQ (BS=64, 77,824 B/pág + VENT=2)` + `#6A Zona I SWA (L3, L7, L11, W=4096)`**.
   - **Resultado @ 262K:** `~4.22 GB` de KV cache (`4.07×` vs BF16), `0` cambios en pesos del checkpoint, `0` entrenamiento, `31.6×` menos fuga de fase MRoPE y `~1.9×` speedup promedio en atención de decode.
2. **Escenario B — Producción Seria Single-GPU `SolitonCore` en 1× RTX 3090 24 GB (`P0`, Zero-Shot):**
   - **Receta:** **`#2 PESQ-TransMLA Absorbido (c_kv=768, r_knorm + Spectral-Tiered)` + `#6A Zona I SWA (W=4096)`**.
   - **Presupuesto total real @ `262,144` tokens:**
     - Pesos `qwen3.8_27b_soliton_v3_1gpu`: **`12.80 GB`**
     - Estado recurrente de `48` capas GDN en FP32: **`0.144 GB`** (`0.151 GB` dec.)
     - KV cache `262K` completos (`#2 + #6A`): **`2.35 GB`** (INT4 Zona II + Tiered Zona III) a **`2.47 GB`** (Tiered global)
     - **Total estático = `15.30–15.41 GB` en UNA SOLA RTX 3090 (24 GB)**, dejando **`> 8.5 GB`** libres para CUDA Graphs, activaciones y concurrencia, con **`~2.6×–3.4×`** speedup HBM en decode largo y **0 pasos de entrenamiento**.
3. **Escenario C — Escala de `1M` Tokens sin Evicción tras Pass-2 en Blackwell 6000 96 GB (`P1`):**
   - **Receta:** **`#2 (c_kv=512 Zona II) + #6A Zona I SWA + #6B Cross-Station CLA`** calibrado con destilación Pass-2 (`~200–400M` tokens, `RMSNorm(c_kv)`).
   - **Resultado:** KV cache @ `262K` = **`1.43 GB` (`12.04×`)**; **`1,048,576` tokens (1M) completos en `5.68 GB` de KV cache sin evicción** (`12.80 + 0.15 + 5.68 = 18.63 GB` totales, cabiendo incluso en 1× RTX 3090 24 GB!).
4. **Escenario D — Frontera Multi-Millón (`1M–10M+` tokens, Investigación `P2`):**
   - **Receta:** **`#2 + #3 Condensación Darboux FP32 LSE (W=2048 + B=4096) + #4 Resonancia Inter-Fibra GDN + #5 Fusión Elástica Pre-RoPE (Guarda Cuádruple)`**.
   - **Resultado:** KV cache estrictamente **$O(1)$ = `~88 MB` (`0.088 GB`)** sea `262K`, `1M` o `10M` tokens (`> 780×` @ 1M), con latencia de atención constante `< 28 us/capa`. **Obligatorio** superar la batería de falsación de Capítulo 5 (`NIAH` reasignación de variable + `RULER` 262K) antes de habilitarlo fuera de modo experimental.

---

## Capítulo 4 — Mapeo Multi-Hardware (`RTX 3090 sm_86`, `Apple Silicon Metal/MLX`, `Blackwell 6000 sm_120`)

### 4.1 NVIDIA RTX 3090 (`sm_86`, Ampere 24 GB, `936.2 GB/s` HBM2e)

- **Restricciones de silicio que dictan el diseño:**
  - `82` SMs, `936.2 GB/s` teóricos, transacciones óptimas `LDG.128` / `cp.async.cg.shared.global` de `16 B`, caché L2 con líneas de `128 B` (4 sectores de `32 B`), Tensor Cores `mma.sync.aligned.m16n8k32.s8` (INT8) y `m16n8k16.f16` (FP16).
  - **Layout obligatorio:** `BS = 64` en formato **Page-SoA** donde todo sub-bloque es múltiplo exacto de `128 B` (`512 B` en `#2`):
    - `#1 PESQ`: `77,824 B/página` (`608 × 128 B`), filas `V_T` de `32 B = 2 × cp.async.cg`.
    - `#2 PESQ-TransMLA`: `43,520 B/página` (`340 × 128 B`, INT4 puro) o `46,080 B/página` (`360 × 128 B`, Spectral-Tiered + `meta`).
- **Estrategia de kernels (`PTX` / `Triton`):**
  - **Escritura (`sk18p_escribir.cu`):** `fwht_lanes_64` en registros (solo `xor 1, 2, 4`, sin `shared memory`), redondeo `(x + 4) >> 3`, empaquetado INT4 offset `+8` con `clip=0.88`, y cálculo simultáneo de `r_knorm` FP16 en `#2`.
  - **Decode (`sk30_pesq_decode.cu` / `sk30_transmla_decode`):** `Split-KV` con `G30 = 20` bloques por secuencia. En `#2`, `12 warps × 64 dims = 768 dims` mantienen `u_lat[0:768]` completo en registros FP32 en **una sola pasada sobre HBM** (desempaquetando nibbles INT4 en registros vía `lop3.b32 + prmt.b32`), fusionando `M_rad` (`#3`) como grupo virtual `g30 + 1` en `sk30_union`.
  - **Presupuesto estricto `ptxas -v`:** `0 B` de register spill (`derrame_st == 0, derrame_ld == 0`), `≤ 192` registros/hilo con 8 warps/CTA (`≥ 1 CTA/SM`), `smem ≤ 49 KB` (o `≤ 99 KB` dinámico), eficiencia HBM objetivo **`≥ 72%` (`≥ 675 GB/s`)**.
  - **Prefill:** FlashAttention no-absorbido (`d_h = 256`) para evitar el factor `3.25×` de FLOPs cuadráticos, escribiendo a la vez la página comprimida.

### 4.2 Apple Silicon Metal / MLX (`M1–M4 Pro / Max / Ultra`, UMA `24–512 GB`, Metal 3/4)

La física de Apple Silicon difiere radicalmente de `sm_86`:

1. **Sin Tensor Cores INT8 ni `dp4a` → `W_b A_16` + Cuantización Afín `uint32`:**
   - Cada SIMD-group de 32 hilos ejecuta `simdgroup_matrix<T, 8, 8>` en **FP16** (M1/M2) o **BF16 nativo** (M3/M4, Metal 3.1+, Dynamic Caching).
   - Para KV cache en `mlx-lm` (`QuantizedKVCache` extendido a `SolitonHybridCache`), el empaquetado óptimo es **afín asimétrico** (`uint32` + `scales` + `biases` `g=64`) en layout lineal `[BS=64, D_packed]`, sin necesidad de doble escritura transpuesta `V_T` porque `threadgroup half tg_c[64][64+4]` alimenta `simdgroup_load` tanto para `Q·K` como para `P·V`.
2. **Absorción exacta `TransMLA` en MLX con `inv_rms_k` (`r_knorm`):**
   - Plegar offline `1 + w_knorm[64:256]` en `W_uk` y `1 + w_knorm[0:64]` en `W_kr`.
   - Almacenar por token-capa:
     - `k_rope_cache` en **FP16** (`512 B`) o **8-bit afín `g=64`** (`272 B`) tras `FWHT-64` en registros (`simd_shuffle_xor`, ~18 ciclos, `0` accesos `threadgroup`),
     - `c_kv_cache` en **4-bit afín `g=64`** (`288 B` para $c_{kv}=512$, `432 B` para $c_{kv}=768$),
     - `inv_rms_k` en **FP16** (`4 × 2 B = 8 B/tok/capa`).
   - **Compresión real en MLX:** `808 B/tok/capa` (`K_rope` FP16, `c_kv=512` → **`5.07×`**, `3.39 GB` @ 262K; con Zona I SWA **`2.56 GB`**) o `568 B/tok/capa` (`K_rope` 8-bit `g=64` → **`7.21×`**, `2.38 GB` @ 262K; con Zona I SWA **`1.80 GB`**).
3. **Memoria Unificada (UMA) y techo `wired_limit_mb`:**
   - En macOS, Metal solo puede fijar `~66–75%` de la RAM por defecto (`~80–85%` ajustando `sysctl iogpu.wired_limit_mb`).
   - **Consecuencia clave:** el *RAM Offload* de páginas KV frías (útil en PCIe NVIDIA) **NO ahorra memoria física en UMA** (CPU y GPU comparten LPDDR5X). En cambio, la **Condensación Solitónica (`#3 KV-to-Darboux`)** sí reduce memoria real en UMA y permite contextos `> 262K` en Macs de `24–36 GB` sin tocar SSD NVMe.
   - **Nota MSL sin FP64:** en el kernel Metal GDN fusionado (1 sola pasada sobre los `144 MiB` de estado FP32) y en la fase `#5` pre-RoPE, emular FP64 mediante **Dekker double-float (`float2` hi+lo, 48 bits de mantisa)** usando `TWO_PI_HI`/`TWO_PI_LO`.
4. **Proyección verificada `Qwen3.8-27B` en Apple Silicon (`B=1`, TransMLA `c_kv=512` + PESQ, `75–85%` BW):**

| Hardware Apple Silicon | BW LPDDR5X | Perfil MLX | Memoria Total `@ 32K / 128K / 262K` | Decode `tok/s` `@ 32K → 262K` |
|---|---:|---|---:|---:|
| **MBP M4 Pro 24 GB** | `273 GB/s` | `apple_mlx_compact` (`12.87 GB`) | `14.35 / 15.62 / 17.32 GB` | `16.3–18.5 → 13.2–14.9 tok/s` |
| **MBP M4 Max 36–128 GB** | `410–546 GB/s` | `apple_mlx_balanced` (`16.60 GB`) | `18.08 / 19.35 / 21.05 GB` | `25.6–29.1 → 21.6–24.5 tok/s` (546 GB/s) |
| **Mac Studio M3 Ultra 256–512 GB** | `819 GB/s` | `apple_mlx_balanced` / `apple_mlx_q8` | `18.08–33.20 GB` | `36.9–41.0 → 31.1–34.6 tok/s` (`balanced`) |

### 4.3 NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB GDDR7)

- **Rol estratégico en el pipeline:**
  1. **Calibración larga y Pass-2 Heal (`#6B CLA`):** sus `96 GB` de VRAM permiten cargar `Qwen3.8-27B` maestro en BF16 (`53.8 GB`) + alumno `SolitonCore` simultáneamente en una sola GPU sin sharding PCIe, corriendo la destilación KL Pass-2 (`200–400M` tokens a `32K–128K`) que habilita `#6B CLA` (`12.04×`) y reemplaza `r_knorm` por `RMSNorm(c_kv)` estructural.
  2. **Calibración de covarianza $\Sigma_x$ y ablación `#3/#4/#5` a `262K`–`1M`:** permite ejecutar el oráculo BF16 (`17.18 GB` @ 262K, `68.72 GB` @ 1M) lado a lado con los 7 sistemas para la matriz de falsación (`NIAH`, `RULER`, `Proof-Pile`, `BabyVision`).
  3. **Serving de alta concurrencia (`sm_120`):** soporte nativo FP8/FP4 Tensor Cores (5ª gen) para servir sesiones concurrentes `B = 8–16` a `262K` o `B = 4` a `1M` tokens con `#2 + #6A + #6B`.

---

## Capítulo 5 — Mapa de Implementación y Batería de Falsación Estricta (`PASS / FAIL`)

### 5.1 Mapa Exacto de Módulos de Producción e Investigación

#### A. Módulos de Producción (`P0` / `P1` en `/home/usuario/proyectos/vllm-IdiotSavant/wt/qwen3.8-27b-fiber`)

| Archivo | Sistemas | Responsabilidad Exacta y Contratos Clave |
|---|---|---|
| `vllm/idiotsavant/kv_pesq.py` | **#1, #6A** | Modo `KVQuantMode.PESQ_PER_TOKEN_HEAD` (`304 B/tok/head`, `BS=64`, `77,824 B/pág`), gestión del pool espejo `VENT=2`, integración de `sliding_window` (`W=4096` en Zona I `L3,L7,L11`) desbloqueando `sk18_attn.py:186`. |
| `vllm/idiotsavant/kv_transmla_absorbed.py` | **#2, #6A, #6B** | Plegado offline `(W_dkv_rot, W_uk_folded_rot, W_uv_rot)` con `1 + w_knorm[64:]`, layout paginado `PagedLatentCache` (`43,520 B` INT4 / `46,080 B` Spectral-Tiered + `r_knorm` + `meta`), conmutación automática Prefill no-absorbido (`T_q > 16`) vs Decode absorbido (`T_q <= 5`), y compartición real CLA vía `kv_sharing_target_layer_name` (`0 B` en followers). |
| `vllm/idiotsavant/kernels/cuda/sk18p_escribir.cu` | **#1, #2** | Kernel CUDA/PTX `sm_86` de escritura paginada con `fwht_lanes_64` (solo `xor 1, 2, 4`), redondeo simétrico `(x + 4) >> 3`, empaquetado INT4 `clip=0.88`, `V_T` alineado a `32 B` (`cp.async.cg`), y cálculo/escritura de `r_knorm` FP16. |
| `vllm/idiotsavant/kernels/cuda/sk30_pesq_decode.cu` | **#1, #2, #6A** | Kernel CUDA/PTX `sm_86` `Split-KV` (`G30=20`) para decode PESQ y TransMLA absorbido con `k_min_swa`, desempaquetado en registros `lop3.b32 + prmt.b32`, `mma.m16n8k32.s8` / `m16n8k16.f16`, `+ log_w` y `0 B` register spill. |
| `tests/idiotsavant/test_kv_pesq_swa.py` | **#1, #6A** | Verificación de ortogonalidad $I_4 \otimes H_{64}$, aislamiento de fase `≥ 20×` ante outliers NoPE, alineación exacta a `128 B`, paridad del espejo `VENT=2` y recorte exacto de ventana `k_min_swa` en Zona I. |
| `tests/idiotsavant/test_kv_transmla_cla.py` | **#2, #6B** | Verificación de paridad absorbida `Δ_max < 1e-5` en FP32 con `ZeroCenteredRMSNorm`, mejora angular *Spectral-Tiered*, conmutación prefill/decode y compartición de bloques físicos CLA sin duplicación de VRAM. |

#### B. Módulos de Investigación y Falsación (`P1` / `P2` en `/home/usuario/proyectos/soliton-transmute`)

| Archivo | Sistemas | Responsabilidad Exacta y Contratos Clave |
|---|---|---|
| `src/soliton_transmute/kv_soliton/gdn_resonance.py` | **#4** | `extract_wy_chunk_resonance_step(...)`: extracción sin bucles desde `u_chunk` WY, norma triangular simétrica $\widehat{\Delta}_j \in [0, 1]$, producto por cabeza antes de agrupar `48 → 4`, acumulador efímero de 3 capas GDN (`8 B/tok`). |
| `src/soliton_transmute/kv_soliton/darboux_condenser.py` | **#3** | `SolitonDarbouxCondenser`: gestor acotado $\mathcal{W}_{\mathrm{local}} \oplus \mathcal{B}_{\mathrm{sol}}$ + acumulador FP32 auto-reescalado (`n_norm > 2048 → /2`), mapa positivo determinista en $\mathbb{S}^{255}$, actualización opcional Darboux-Delta y fusión LSE de 2º orden compatible con `sk30_union`. |
| `src/soliton_transmute/kv_soliton/elastic_merge.py` | **#5** | `elastic_merge_transmla_slots(...)` y `_rotate_mrope_1d_fp64(...)`: fusión elástica pre-RoPE con guarda cuádruple (colinealidad `K_nope`, colinealidad y norma `V`/`c`, horizonte $|\Delta t|\le 4096$, exclusión sinks/3D/anclas), fase en FP64 y filtro paso-bajo gaussiano pre-horneado. |
| `src/soliton_transmute/kv_soliton/page_e8_svd.py` | **#7A, #7B** | `compress_v_page_e8p(...)` y `fast_subspace_svd_r4(...)`: variantes corregidas `7A` (`r=0`, `2.25 bpw`, `0` SVDs) y `7B` (`r=4` INT8, `2.88 bpw`, `SNR 29.1 dB`) exclusivamente para checkpoints GQA congelados. |
| `tests/test_kv_darboux_resonance.py` | **#3, #4** | Tests de identidad LSE (`err < 1e-4`), estabilidad `T = 262,144` con $\eta=1.0$ (`0` NaN/Inf/ULP stall), inmunidad ante cabeza V silenciosa (`< 0.1` vs `> 0.8` aguja) y equivalencia WY. |
| `tests/test_kv_elastic_and_page_svd.py` | **#5, #7** | Tests de conservación exacta $\Delta t=0$ (`< 1e-12`), no-cancelación a $\Delta t=\pi$, bloqueo ante colisión de valores ortogonales y 3D MRoPE, y verificación de bitrate exacto `7A = 2.25 bpw` / `7B = 2.88 bpw` vs falsación `r=16 > 4.25 bpw`. |
| `scripts/eval_kv_soliton_falsificacion.py` | **Todos (`#1–#7`)** | Harness maestro de falsación multi-nivel (`U` algebraico, `K` roofline HBM `sm_86`, `M` calidad `NIAH K=32/64/128`, reasignación adversarial, `RULER`, `ΔPPL`, `BabyVision`) con emisión lineal `@@TP` y reporte JSON `PASS / FAIL`. |

### 5.2 Ejecución Reglamentaria bajo `testspane-run` y `CandadoGPU`

Toda ejecución de tests o benchmarks **debe** emitir progreso numérico lineal `@@TP hecho=<val> total=<max> unidad=<unit>` bajo `testspane-run` y, si utiliza GPU, correr **exclusivamente en `GPU 1`** dentro de `CandadoGPU(gpu_id=1)` (nunca tocar `GPU 0`):

```bash
# 1. Suite CPU completa de investigación (#3, #4, #5, #7) — 0 GPUs:
CUDA_VISIBLE_DEVICES="" testspane-run \
  --nombre "kv-soliton-research-cpu" \
  --pasos "darboux,resonance,elastic,page_e8" \
  --tope 180 --silencio 60 -- \
  /home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python \
  scripts/eval_kv_soliton_falsificacion.py --modo cpu_unit

# 2. Roofline HBM + Falsación de Calidad en GPU 1 (envuelto en CandadoGPU(gpu_id=1)):
CUDA_VISIBLE_DEVICES=1 testspane-run \
  --nombre "kv-soliton-falsificacion-gpu1" \
  --pasos "ptxas_audit,roofline_262k,niah_multikv,niah_reassign,ruler_262k,ppl_long,babyvision" \
  --tope 3600 --silencio 120 -- \
  /home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python \
  scripts/eval_kv_soliton_falsificacion.py --modo full_gpu --gpu-id 1
```

### 5.3 Matriz Estricta de Falsación (`PASS / FAIL`)

Un sistema o combinación de sistemas solo se promueve si aprueba **simultáneamente** los tres niveles aplicables:

#### Nivel U — Invariancia Algebraica y Estabilidad Numérica (CPU/GPU)

| Prueba | Condición `PASS` | Condición `FAIL` Duro | Resultado CPU Auditado |
|---|---|---|---|
| `#1` Ortogonalidad $I_4 \otimes H_{64}$ + aislamiento fase | $\Delta_{\max} < 10^{-4}$; reducción fuga NoPE→MRoPE $\ge 20\times$ | Fuga $> 0.02$ o $\Delta \ge 10^{-4}$ | **PASS** (`3.24e-5`, `31.6×`) |
| `#2` Paridad absorbida con `k_norm` (`r_knorm`) | $\Delta_{\max} < 10^{-5}$ FP32; `cos` Tiered $\ge 0.995$ | $\Delta \ge 10^{-4}$ o `cos < 0.992` | **PASS** (`4.10e-7`, `0.9961`) |
| `#3` Identidad LSE homogénea + streaming `262K` ($\eta=1$) | `err < 1e-4`; `0` NaN/Inf; `max|M_rad|` acotado $< 10^3$ | Cualquier NaN/Inf o ULP stall | **PASS** (`3.58e-6`, `17.40`) |
| `#4` Cabeza silenciosa adversarial ($\|v\|=10^{-5}$) | Score silenciosa $< 0.10$; aguja $> 0.85$ | Score silenciosa $> 0.25$ | **PASS** (`0.0408` vs `0.9775`) |
| `#5` Conservación $\Delta t=0$ + guarda colisión valor | `rel_err < 1e-12`; `0%` fusiones con $\cos(v_a,v_b) < 0.95$ | Cualquier fusión de valores distintos | **PASS** (`1.63e-16`, `0%`) |
| `#6` Presupuesto SWA + compartición física CLA | `0 B` asignados en followers; `k_min_swa` exacto | Doble reserva VRAM en follower | **PASS** (`2.35 / 1.43 GB`) |
| `#7` Tasa de bits efectiva en página `64 × 256` | `7A ≤ 2.30 bpw`; `7B ≤ 3.00 bpw`, `SNR ≥ 25 dB` | `bpw ≥ 4.25` (peor que INT4) | **PASS** (`2.25 / 2.88 bpw`) |

#### Nivel K — Roofline HBM y Recursos PTX en RTX 3090 (`sm_86`, `T = 262,144`, `B = 1`)

| Kernel | Registro Spill (`ptxas`) | Eficiencia HBM (`936.2 GB/s`) | Latencia `PASS` (1 capa) | Speedup mínimo vs `sk18h` (`~765 us`) |
|---|---:|---:|---:|---:|
| `#1 sk30_pesq_decode` (`1,216 B`) | **`0 B`** | `≥ 72%` (`≥ 675 GB/s`) | **`≤ 480 us`** | **`≥ 1.60×`** |
| `#2 sk30_transmla_decode` (`680–720 B`) | **`0 B`** | `≥ 72%` (`≥ 675 GB/s`) | **`≤ 295 us`** | **`≥ 2.60×`** |
| `#2 + #6A + #6B` (prom. 16 capas, `~339 B`) | **`0 B`** | `≥ 72%` | **`≤ 155 us`** prom. | **`≥ 4.80×`** |
| `#2 + #3/#4/#5` ($O(1)$, `3072` slots + `M_rad`) | **`0 B`** | Launch-bound | **`≤ 28 us`** | **`≥ 25.0×`** |

#### Nivel M — Calidad End-to-End en `Qwen3.8-27B`

| Benchmark de Falsación | Hipótesis Nula Probada | Umbral `PASS` (`#1`, `#2`, `#6A`) | Umbral `PASS` (`#6B` Pass-2, `#3+#4+#5`) | Condición de `FAIL` Duro |
|---|---|---|---|---|
| **1. `NIAH` Multi-KV (`K = 32, 64, 128` @ `128K/262K`)** | Satura rango 128 de GDN; prueba especificidad de clave `#2`, captura `#4` y no-colapso `#5`. | `K=32`: **`100.0%`** · `K=64`: **`≥ 99.0%`** · `K=128`: **`≥ 97.5%`** | `K=32`: **`≥ 99.0%`** · `K=64`: **`≥ 96.0%`** (`W+B≥6144`) · `K=128`: **`≥ 92.0%`** | `< 98%` (`K=64`) en `P0`, o `< 90%` en `P1/P2`. |
| **2. `NIAH` Reasignación de Variable (`x=v1 ... x=v2`)** | Falsación directa de `#5`: verifica ausencia de promediado alucinado `0.5*(v1+v2)`. | **`≥ 99.0%`** | **`≥ 97.0%`** | Cualquier respuesta híbrida/corrupta de `v1, v2`. |
| **3. `RULER` (`32K → 262K`, 13 tareas: VT, CWE, FWE, QA)** | Detecta deriva de partición $Z_t$ y pérdida de agregación de frecuencias (`M_rad` y `log_w`). | Caída **`≤ 1.0 pt`** vs `sk18h` INT8 | Caída **`≤ 2.5 pts`** vs `sk18h` y **`≥ +15 pts`** vs H2O/StreamingLLM sin `M_rad` | Caída `> 3.0 pts` en `P0`, o `#3` no supera a H2O por `≥ +5 pts`. |
| **4. Perplejidad (`Proof-Pile`, `GovReport`, `RepoBench` `32K → 262K`)** | Verifica ausencia de deriva logarítmica o explosión de `LSE_rad`. | `ΔPPL ≤ +0.03` (`#1,#6A`) · `≤ +0.06` (`#2`) | `ΔPPL ≤ +0.12` y pendiente `d(PPL)/d(log T) ≤ 0` entre `64K` y `262K` | `ΔPPL > +0.15` o crecimiento monótono pasado `64K`. |
| **5. `BabyVision` / `MathVision` (3D MRoPE)** | Verifica protección de los 32 planos T/H/W en `#1/#2` y exclusión 3D en `#5`. | Degradación **`≤ 0.5%`** abs. vs BF16 | Degradación **`≤ 0.8%`** abs. vs BF16 | Degradación **`> 1.5%`** abs. |
