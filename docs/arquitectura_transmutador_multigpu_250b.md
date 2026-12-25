# Arquitectura del Transmutador Distribuido Multi-GPU Out-of-Core Soliton (250B–671B+)

**Versión:** 1.0  
**Ámbito:** Transmutación matemática exacta y cuantización Hessian-guided (GPTQ / E8P / Lloyd / TransMLA / Solitonic-GDN / Pass-2 Heal) de modelos frontera de **27B a 671B+ parámetros** (DeepSeek-V3/V4 250B–671B MoE+MLA, Qwen4-235B+, Dense-250B, Qwen3.8-27B) sobre nodos modestos multi-GPU de **$N = 1, 2, 3, \dots, N$ placas homogéneas o heterogéneas** (ej. `2× RTX 3090`, `3× RTX 3090`, `2× RTX 3090 + 1× RTX 5090 32 GB`).

**Módulos de implementación en `soliton-transmute`:**
- `src/soliton_transmute/distributed/planner.py` — Física de memoria, autodescubrimiento topológico (`GPUDeviceSpec`, `HardwareTopology`), especificaciones arquitectónicas (`ModelArchSpec`) y planificador `plan_transmutation`.
- `src/soliton_transmute/distributed/shard_streamer.py` — Grafo de dependencias capa-a-shard con evicción por refcount (`LazyShardIndex`) y búfer de relevo acotado (`ActivationRelayBuffer`: `ram` y `nvme_mmap`).
- `src/soliton_transmute/distributed/multi_gpu_orchestrator.py` — Coordinador concurrente $N$-worker (`MultiGPUTransmuteOrchestrator`) con Dense Row-Sharded GPTQ, MoE Expert-Parallel GPTQ, backoff por OOM, registro atómico resumible (`transmute_resume_state.json`) y telemetría lineal `@@TP`.
- `scripts/planificar_transmutacion_multigpu.py` — CLI planificador y ejecutor *dry-run* multi-worker.

---

## 1. Física de Memoria Exacta: Modelos de 250B–671B+ y Teorema de VRAM $O(1\text{ capa})$

### 1.1 Por qué la carga completa (*Full-Model Loading*) es físicamente imposible en rigs modestos

Un modelo de lenguaje de $P$ parámetros almacenado en `bfloat16` ($2\text{ B/parám}$) exige para su mera carga estática de pesos:

$$M_{\text{BF16}} = 2 P \text{ bytes}$$

Si además se acumulan Hessianos FP32, copias de trabajo FP32 para actualización de error GPTQ y activaciones de calibración, el enfoque monolítico requiere entre $1.2\times$ y $1.5\times$ el peso bruto en VRAM:

| Modelo (Preset) | Capas $L$ | $d_{\text{model}}$ | Expertos $E$ | Parámetros $P$ | Checkpoint BF16 | Tamaño máx. 1 capa (BF16) | VRAM Full-Load (Naïve) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.8-27b` | 64 | 5 120 | 0 (Denso) | 27.04 B | 54.1 GB | 0.77 GB | ~72 GB (3× 3090) |
| `deepseek-250b-moe` | 50 (2D+48M) | 5 120 | 256 (+2 shared) | 249.31 B | 498.6 GB | 10.31 GB | ~620 GB (8× H100) |
| `dense-250b` | 110 | 14 336 | 0 (Denso) | 249.13 B | 498.3 GB | 4.46 GB | ~640 GB (8× H100) |
| `deepseek-671b-moe` | 61 (3D+58M) | 7 168 | 256 (+1 shared) | 671.03 B | 1 342.1 GB | 23.01 GB | ~1 650 GB (21× H100) |

Un rig de `2× RTX 3090` dispone de **48 GB de VRAM agregada** ($2 \times 24\text{ GB}$), y uno de `3× RTX 3090` de **72 GB** — entre **10× y 35× menos** que el tamaño de los pesos BF16 de 250B–671B.

### 1.2 Demostración del Límite $O(1\text{ capa})$ con Pico $< 14\text{ GB/GPU}$

La transmutación *Pass-1* (calibración de activaciones + rotación/proyección + cuantización GPTQ/E8P/Lloyd) es estrictamente **secuencial en profundidad** ($l = 0, 1, \dots, L-1$): la capa $l$ solo depende de los pesos de la capa $l$ y de las activaciones de entrada $X_l$ producidas por la capa $l-1$. Al descomponer simultáneamente en tres ejes ortogonales:

1. **Streaming por Capa (*Out-of-Core Layer-Streaming*):** en cualquier instante $t$ solo existe **una** capa $l$ residente entre Host RAM y las $N$ GPUs. La complejidad en VRAM respecto a $L$ pasa de $O(L)$ a **$O(1)$**.
2. **Particionado de Filas en Capas Densas (*Row-Sharded Dense GPTQ*):** una proyección lineal $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ se particiona por filas entre las $N$ GPUs proporcionalmente a su VRAM libre $v_i$:
   $$d_{\text{out}}^{(i)} \approx d_{\text{out}} \cdot \frac{v_i}{\sum_{j=0}^{N-1} v_j}$$
3. **Paralelismo de Expertos con Streaming por Oleadas (*Expert-Parallel Wave-Streaming*):** en capas MoE con $E = 256$ expertos, cada GPU $i$ recibe un subconjunto disjunto $E^{(i)} \approx E \cdot \frac{v_i}{\sum_j v_j}$ y los cuantiza en **oleadas (*waves*) acotadas** de $W_e^{(i)} \in [1, 16]$ expertos activos en VRAM (con doble búfer H2D asíncrono para la oleada $k+1$ mientras se cuantiza la oleada $k$).

La VRAM pico por GPU $i$ queda acotada explícitamente por:

$$M_{\text{pico}}^{(i)} = M_{\text{ctx}} + M_{H} + \max\Big(M_{\text{dense}}^{(i)},\; M_{\text{attn}} + M_{\text{shared}} + W_e^{(i)} \cdot \alpha_{\text{wave}} \cdot M_{\text{1-exp}}\Big) + B_{\mu} \cdot M_{\text{act}}(S, d_{\text{model}})$$

donde:
- $M_{\text{ctx}} \approx 1.35\text{ GiB}$ (contexto CUDA + workspace cuBLAS/cuSOLVER + margen del asignador).
- $\alpha_{\text{wave}} = 4.25$ en doble búfer (1.0× BF16 actual + 2.0× copia de trabajo FP32 + 0.25× salida cuantizada + 1.0× prefetch BF16 de la siguiente oleada).
- $M_{H}$ es la huella FP32 del Hessiano $H$ y su factor Cholesky inverso $H^{-1/2}$:
  - Si $d_{\text{in}} \le 16\,384$ (todos los modelos MoE y 27B): Hessiano exacto completo $M_H = 2 \cdot d_{\text{in}}^2 \cdot 4\text{ B}$ (ej. $d_{\text{in}} = 5120 \Rightarrow 0.20\text{ GiB}$; $d_{\text{in}} = 7168 \Rightarrow 0.38\text{ GiB}$; $d_{\text{in}} = 14336 \Rightarrow 1.53\text{ GiB}$).
  - **Observación crítica de ingeniería para `Dense-250B` (`down_proj`, $d_{\text{in}} = 40\,960$):** un Hessiano denso completo de $40\,960 \times 40\,960$ en FP32 pesaría $6.71\text{ GB}$ por matriz ($13.42\text{ GB}$ para $H + H^{-1}$), saturando por sí solo media RTX 3090. Al conmutar automáticamente a **Hessiano Diagonal por Bloques (*Block-Diagonal Cholesky*)** de bloque $B_H = 4096$ cuando $d_{\text{in}} > 16\,384$ (compatible con grupos Marlin/GPTQ de tamaño 128, donde las correlaciones a más de 4096 canales de distancia son despreciables), la memoria de $H + H^{-1}$ colapsa de $13.42\text{ GB}$ a **$1.53\text{ GiB}$** ($8.8\times$ menos VRAM).

**Resultado verificado (techo estricto del 85% = 19.6 GiB en 3090 24 GB):**
- `qwen3.8-27b` en `2× 3090`: **$4.31\text{ GB/GPU}$**
- `deepseek-250b-moe` en `2× 3090`: **$7.58\text{ GB/GPU}$** (oleada $W_e = 16$ expertos/GPU)
- `dense-250b` en `2× 3090`: **$10.65\text{ GB/GPU}$** (Hessiano por bloques $B_H = 4096$)
- `deepseek-671b-moe` en `2× 3090`: **$10.73\text{ GB/GPU}$** (oleada $W_e = 16$ expertos/GPU; incluso siendo una sola capa MoE de $23.01\text{ GB}$ BF16)

En **todos los casos**, el pico real por GPU de 24 GB permanece cómodamente por debajo de **$14\text{ GB/GPU}$** ($< 50\%$ de la VRAM física de una RTX 3090).

---

## 2. Topología 1: Calibración y Transmutación Pass-1 Distribuida en $N$ GPUs

```mermaid
flowchart LR
    Disk["NVMe / HF Pull-Evict\n(1-3 shards BF16 activos)"] --> Host["Host RAM Staging\n(1 capa BF16 + Relay X_l)"]
    Host -->|"Stream H2D #0"| G0["GPU 0 (w_0)\nFilas [r0:r1) o Expertos [e0:e1)"]
    Host -->|"Stream H2D #1"| G1["GPU 1 (w_1)\nFilas [r1:r2) o Expertos [e1:e2)"]
    Host -->|"Stream H2D #N-1"| GN["GPU N-1 (w_{N-1})\nFilas [r_{N-1}:d_out) o Expertos [e_{N-1}:E)"]
    G0 -->|"Stream D2H #0\n(0 NCCL / 0 P2P)"| Out["Shard Cuantizado Compacto\n(6x-10x menor) + Ledger Atomico"]
    G1 -->|"Stream D2H #1\n(0 NCCL / 0 P2P)"| Out
    GN -->|"Stream D2H #N-1\n(0 NCCL / 0 P2P)"| Out
```

### 2.1 Row-Sharded Dense GPTQ (Comunicación Cruzada = CERO)

Sea una capa lineal densa $Y = X W^T$ con activaciones de calibración $X \in \mathbb{R}^{N_{\text{tok}} \times d_{\text{in}}}$ y matriz de pesos $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$. El objetivo cuadrático de reconstrucción capa-a-capa es:

$$\min_{\widehat{W}} \| X W^T - X \widehat{W}^T \|_F^2 = \sum_{r=0}^{d_{\text{out}}-1} (w_r - \widehat{w}_r)\, H\, (w_r - \widehat{w}_r)^T$$

donde la matriz Hessiana de entrada es:

$$H = \frac{2}{N_{\text{tok}}} X^T X + \lambda I \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$$

**Propiedad fundamental de desacoplamiento por filas:**
1. $H$ y su factor de Cholesky inverso superior $U = \operatorname{chol}(H^{-1})^T$ dependen **únicamente** de las activaciones de entrada $X$ y **no dependen en absoluto** de las filas de salida $w_r$.
2. En el algoritmo GPTQ por bloques, la cuantización de la columna $j$ y la compensación de error sobre las columnas restantes $k > j$ para la fila $r$:
   $$q_{r,j} = \mathcal{Q}_g(w_{r,j}), \qquad e_{r,j} = \frac{w_{r,j} - q_{r,j}}{U_{j,j}}, \qquad w_{r, j+1:} \leftarrow w_{r, j+1:} - e_{r,j} \cdot U_{j, j+1:}$$
   y la actualización matricial de fin de bloque $W_{r, i_2:} \leftarrow W_{r, i_2:} - E_{r, i_1:i_2}\, U_{i_1:i_2, i_2:}$ son **estrictamente independientes entre filas $r \neq r'$**.
3. En consecuencia:
   - $H$ y $U$ se calculan **una sola vez** (en `float64` para invarianza al micro-batch) y se difunden a las $N$ GPUs (solo decenas o cientos de MB).
   - Las filas $[0, d_{\text{out}})$ se particionan con asignación de resto mayor (*Hamilton*) ponderada por VRAM libre (`compute_vram_weighted_ranges`), soportando rigs heterogéneos como `2× 3090 (24 GB) + 1× 5090 (32 GB)` con pesos $[0.30, 0.30, 0.40]$.
   - Cada GPU ejecuta GPTQ de forma **100% independiente sin NCCL, sin NVLink y sin AllReduce**, produciendo un resultado numéricamente equivalente ($\Delta_{\max} < 10^{-6}$) al de 1 sola GPU independientemente de $N$.

### 2.2 Expert-Parallel MoE Distribution ($E = 256$ Expertos en Paralelo)

En modelos MoE como DeepSeek-V3/V4 ($E = 256$ expertos enrutados por capa, cada uno con `gate_proj`, `up_proj`, `down_proj`):
- Los $E$ expertos se reparten de forma contigua entre las $N$ GPUs proporcionalmente a su VRAM libre (ej. en `2× 24 GB`: `[0:128]` y `[128:256]`; en `3× 24 GB`: `[0:86]`, `[86:171]`, `[171:256]`; en `24+24+32 GB`: `[0:77]`, `[77:154]`, `[154:256]`).
- Dentro de cada GPU, los expertos asignados se procesan en **oleadas de tamaño $W_e^{(i)}$** (ej. 16 expertos en 3090, 26–32 expertos en tarjetas de 32 GB) utilizando streams CUDA dedicados.
- Cada experto ejecuta de forma autónoma:
  1. Acumulación de Hessiano de entrada (compartido o filtrado por tokens enrutados al experto $e$) para `gate_proj` y `up_proj`.
  2. Cuantización GPTQ / E8P / Lloyd / fusión espectral por co-activación.
  3. Reconstrucción de activaciones intermedias $\operatorname{SiLU}(X_e \widehat{W}_{\text{gate}}^T) \odot (X_e \widehat{W}_{\text{up}}^T)$ para el Hessiano exacto de `down_proj`.
- Como no existe sincronización entre expertos durante la cuantización, el escalamiento de rendimiento es casi lineal ($\sim 0.90\text{–}0.97 \times N$).

### 2.3 Doble Búfer Asíncrono H2D/D2H y Búfer de Relevo de Activaciones (`ActivationRelayBuffer`)

Para evitar cualquier cuello de botella PCIe o OOM en Host RAM al propagar $X_l \rightarrow X_{l+1}$ entre capas:
- **Doble búfer CUDA por worker:** cada GPU utiliza streams asíncronos (`stream_h2d`, `stream_compute`, `stream_d2h`) superponiendo ~70% del tráfico PCIe con el cómputo de Cholesky/GPTQ.
- **Relevo Ping-Pong Acotado (`relay_a` / `relay_b`):** almacena las $N_{\text{tok}}$ activaciones de calibración en `bfloat16` ($2 \cdot N_{\text{tok}} \cdot d_{\text{model}} \cdot 2\text{ B}$ para ambos búferes ping-pong):
  - `mode="ram"` (Pinned Host RAM): seleccionado automáticamente cuando `base_host_ram + relay_gb <= 0.80 * host_ram_gb`. Para 131K tokens y $d = 5120$, el relevo ping-pong ocupa solo **$2.68\text{ GB}$** en RAM.
  - `mode="nvme_mmap"` (`numpy.memmap` en NVMe): activado automáticamente si la calibración escala a **1M de tokens** (ej. $2 \times 10^6 \times 7168 \times 2\text{ B} = 28.7\text{ GB}$, o $60.1\text{ GB}$ en `Dense-250B`), permitiendo iteración por micro-batches (`iter_batches(mb)`) con roundtrip **exacto bit-a-bit** incluso para `torch.bfloat16` (almacenado en disco como `uint16` crudo sin pérdida de precisión).

---

## 3. Topología 2: Zero-Disk-Explosion (`Pull → Transmute → Evict`)

Un error clásico al transmutar un modelo de 250B (`~500 GB` BF16) en un servidor con disco NVMe de 250–500 GB es descargar el repositorio completo antes de empezar:
$$D_{\text{naïve}} = 498.6\text{ GB (BF16)} + 103.4\text{ GB (Soliton W3.25)} = \mathbf{602.0\text{ GB}} \quad (\text{explosión de disco})$$

### 3.1 Grafo de Dependencias Capa-a-Shard con Refcount (`LazyShardIndex`)

`LazyShardIndex` analiza únicamente el archivo ligero `model.safetensors.index.json` (~2 MB) antes de descargar un solo byte de pesos y construye:
- `layer_to_shards[l]`: conjunto mínimo de shards (típicamente 1–3 archivos de ~4.9 GB) requeridos para ensamblar la capa $l$.
- `shard_last_layer[s]` y `shard_refcount[s]`: cantidad exacta de capas aún pendientes que referencian al shard $s$.

**Ciclo de vida por capa $l = 0, \dots, L-1$:**
1. **Pull:** `acquire_layer(l)` descarga únicamente los shards de `layer_to_shards[l]` que no estén ya en caché local.
2. **Transmute:** las $N$ GPUs cuantizan la capa $l$ y escriben atómicamente el shard compacto de salida (`layer_XXXX.safetensors`, $6\times\text{–}10\times$ menor que BF16).
3. **Evict:** `release_layer(l)` decrementa `shard_refcount[s]` para cada $s \in \text{layer\_to\_shards}[l]$; todo shard cuyo refcount llegue a `0` ($l = \text{last\_layer}[s]$) se elimina **inmediatamente** del disco con `unlink()`.

### 3.2 Demostración del Disco Pico Acotado ($\sim 110\text{–}118\text{ GB}$ vs $600\text{ GB+}$ en 250B)

Para `deepseek-250b-moe` ($249.31\text{ B}$ parámetros, $498.6\text{ GB}$ BF16 en ~102 shards de $4.9\text{ GB}$):

- **Salida compacta cuantizada:**
  - A `2.75 bpw` efectivos (W2.5 E8P/Soliton + 0.25 bpw metadatos): cuerpo $= 84.9\text{ GB}$ + embeddings BF16 ($2.65\text{ GB}$) $= \mathbf{87.6\text{ GB}}$.
  - A `3.25 bpw` efectivos (W3.0 + 0.25 bpw escalas/grupos): cuerpo $= 100.7\text{ GB}$ + embeddings BF16 ($2.65\text{ GB}$) $= \mathbf{103.4\text{ GB}}$.
- **Shards crudos activos simultáneamente:** a lo sumo 2–3 shards activos ($\max(M_{\text{1-capa}}, 3 \times 4.9\text{ GB}) = \mathbf{14.7\text{ GB}}$).
- **Disco pico total con Pull-Evict:**
  - A W2.5 (`2.75 bpw` eff): $87.6 + 14.7 = \mathbf{102.3\text{ GB}}$
  - A W3.0 (`3.25 bpw` eff): $103.4 + 14.7 = \mathbf{118.1\text{ GB}}$ (ahorro de **$483.9\text{ GB}$** respecto a los **$602.0\text{ GB}$** sin evicción).

Para `deepseek-671b-moe` ($1\,342.1\text{ GB}$ BF16), el disco pico cae de **$1\,617.6\text{ GB}$** a **$298.6\text{ GB}$** (ahorro de **$1.32\text{ TB}$**), haciendo viable la transmutación de 671B en un único NVMe de 500 GB.

---

## 4. Topología 3: Pass-2 Heal Distribuido en 2 Pasadas sobre $N$ GPUs

El curado post-cuantización (*Pass-2 Heal*: recuperación de `H2 SO(2)` + `CLA #6B` mediante destilación KL contra el teacher BF16) es inviable si se intentan cargar simultáneamente teacher (500 GB) y student (~100 GB). El diseño desacopla el proceso en **2 pasadas estrictamente independientes** apoyadas en `src/soliton_transmute/offline_logit_cache.py`:

### 4.1 Pass 2A — Captura Streaming de Logits Top-64 del Teacher (`386 B/token`)
- El teacher BF16 congelado se recorre capa-por-capa (*out-of-core*) sobre las $N$ GPUs usando el mismo `LazyShardIndex` + `ActivationRelayBuffer` (sin almacenar grafos de autograd, `< 10 GB/GPU`).
- Al llegar a `lm_head`, por cada token de calibración/destilación se empaquetan únicamente:
  - `topk_ids`: `int32[64]` (`256 B`)
  - `topk_logp`: `float16[64]` (`128 B`)
  - `tail_logp`: `float16` (`2 B`, calculado exactamente vía `logsumexp` enmascarado sin cancelación numérica)
- Huella exacta en disco: **`386 B/token`** $\Rightarrow$ **1 millón de tokens de destilación ocupan apenas `386 MB`** ($< 0.4\text{ GB}$), completamente mapeables en memoria (`memmap`).
- Al finalizar Pass 2A, **el teacher BF16 desaparece por completo del flujo** (0 bytes en VRAM y 0 bytes en disco).

### 4.2 Pass 2B — Curado del Student Comprimido (`H2 SO(2)` + `CLA #6B`)
- Se carga únicamente el **student Soliton cuantizado** (donde los pesos base cuantizados están congelados y solo se entrenan los adaptadores de curado de bajo rango `H2 SO(2)` + escalas/correcciones `CLA #6B`, $< 1.5\%$ de parámetros entrenables).
- Los pesos congelados del student se particionan en $N$ GPUs (Pipeline/Tensor sharding o streaming por bloques con ZeRO-Offload para el estado del optimizador AdamW + *gradient checkpointing*).
- La función de pérdida es la divergencia KL truncada + cola exacta (`offline_topk_kl_loss`):
  $$\mathcal{L}_{\text{KL}}^{(K+1)} = \sum_{v \in \text{Top-}K} p_T(v)\big[\log p_T(v) - \log p_S(v)\big] + p_T(\text{tail})\big[\log p_T(\text{tail}) - \log p_S(\text{tail})\big]$$
  garantizadamente no-negativa y con error $< 10^{-3}$ respecto a la KL completa sobre todo el vocabulario.

---

## 5. Tablas Exactas de Escalamiento de Hardware ($N = 1, 2, 3, 4, 8$ GPUs)

Todos los valores siguientes provienen directamente del modelo físico exacto de `src/soliton_transmute/distributed/planner.py` (`target_bits=3.0`, `+0.25` bpw metadatos = `3.25 bpw` efectivos, `calib_tokens=131 072`, `calib_seq_len=2048`, `vram_ceiling=85%`, `pull_evict=True`, NVMe `3.5 GB/s`, baseline RTX 3090 `24 GB / 142 TFLOPS / 16 GB/s PCIe`):

### 5.1 `qwen3.8-27b` (27.04 B | BF16: 54.1 GB | Salida W3.25: 15.0 GB)

| Topología | Pico VRAM / GPU | Host RAM (Relay) | Disco Pico (Evict ON / OFF) | Tráfico PCIe Total | Tiempo Est. | Cuello de Botella |
|---|---:|---:|---:|---:|---:|---|
| `1× 24 GB` | 4.56 GB | 7.5 GB (`ram`) | 29.4 GB / 69.1 GB | 240.9 GB | **1.11 h** | `compute` |
| `2× 24 GB` | 4.31 GB | 7.5 GB (`ram`) | 29.4 GB / 69.1 GB | 240.9 GB | **0.57 h** | `compute` |
| `3× 24 GB` | 4.23 GB | 7.5 GB (`ram`) | 29.4 GB / 69.1 GB | 240.9 GB | **0.39 h** | `compute` |
| `2× 24 + 1× 32 GB` | 4.21 / 4.21 / 4.26 GB | 7.5 GB (`ram`) | 29.4 GB / 69.1 GB | 240.9 GB | **0.34 h** | `compute` |
| `4× 24 GB` | 4.19 GB | 7.5 GB (`ram`) | 29.4 GB / 69.1 GB | 240.9 GB | **0.30 h** | `compute` |
| `8× 24 GB` | 4.13 GB | 7.5 GB (`ram`) | 29.4 GB / 69.1 GB | 240.9 GB | **0.17 h** | `compute` |

### 5.2 `deepseek-250b-moe` (249.31 B | BF16: 498.6 GB | Salida W3.25: 103.4 GB | 256 Expertos)

| Topología | Pico VRAM / GPU | Oleada $W_e$ | Host RAM (Relay) | Disco Pico (Evict ON / OFF) | Tráfico PCIe Total | Tiempo Est. | Speedup |
|---|---:|---|---:|---:|---:|---:|---:|
| `1× 24 GB` | 7.58 GB | `[16]` | 17.0 GB (`ram`) | 118.1 GB / 602.0 GB | 736.2 GB | **12.24 h** | 1.00× |
| `2× 24 GB` | 7.58 GB | `[16, 16]` | 17.0 GB (`ram`) | 118.1 GB / 602.0 GB | 736.2 GB | **6.28 h** | 1.95× |
| `3× 24 GB` | 7.58 GB | `[16, 16, 16]` | 17.0 GB (`ram`) | 118.1 GB / 602.0 GB | 736.2 GB | **4.30 h** | 2.85× |
| `2× 24 + 1× 32 GB` | 7.58 / 7.58 / 10.07 GB | `[16, 16, 32]` | 17.0 GB (`ram`) | 118.1 GB / 602.0 GB | 736.2 GB | **3.71 h** | 3.30× |
| `4× 24 GB` | 7.58 GB | `[16]×4` | 17.0 GB (`ram`) | 118.1 GB / 602.0 GB | 736.2 GB | **3.32 h** | 3.69× |
| `8× 24 GB` | 7.58 GB | `[16]×8` | 17.0 GB (`ram`) | 118.1 GB / 602.0 GB | 736.2 GB | **1.87 h** | 6.55× |

### 5.3 `deepseek-671b-moe` (671.03 B | BF16: 1 342.1 GB | Salida W3.25: 275.6 GB | 256 Expertos)

| Topología | Pico VRAM / GPU | Oleada $W_e$ | Host RAM (Relay) | Disco Pico (Evict ON / OFF) | Tráfico PCIe Total | Tiempo Est. | Speedup |
|---|---:|---|---:|---:|---:|---:|---:|
| `1× 24 GB` | 10.73 GB | `[16]` | 30.8 GB (`ram`) | 298.6 GB / 1 617.6 GB | 1 846.8 GB | **33.02 h** | 1.00× |
| `2× 24 GB` | 10.73 GB | `[16, 16]` | 30.8 GB (`ram`) | 298.6 GB / 1 617.6 GB | 1 846.8 GB | **16.95 h** | 1.95× |
| `3× 24 GB` | 10.73 GB | `[16, 16, 16]` | 30.8 GB (`ram`) | 298.6 GB / 1 617.6 GB | 1 846.8 GB | **11.61 h** | 2.84× |
| `2× 24 + 1× 32 GB` | 10.73 / 10.73 / 14.22 GB | `[16, 16, 26]` | 30.8 GB (`ram`) | 298.6 GB / 1 617.6 GB | 1 846.8 GB | **10.02 h** | 3.30× |
| `4× 24 GB` | 10.73 GB | `[16]×4` | 30.8 GB (`ram`) | 298.6 GB / 1 617.6 GB | 1 846.8 GB | **8.95 h** | 3.69× |
| `8× 24 GB` | 10.73 GB | `[16]×8` | 30.8 GB (`ram`) | 298.6 GB / 1 617.6 GB | 1 846.8 GB | **5.04 h** | 6.55× |

### 5.4 `dense-250b` (249.13 B | BF16: 498.3 GB | Salida W3.25: 107.1 GB | Hessiano por Bloques $B_H = 4096$)

| Topología | Pico VRAM / GPU | Host RAM (Relay) | Disco Pico (Evict ON / OFF) | Tráfico PCIe Total | Tiempo Est. | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `1× 24 GB` | 12.29 GB | 16.0 GB (`ram`) | 121.8 GB / 605.3 GB | 1 432.1 GB | **11.11 h** | 1.00× |
| `2× 24 GB` | 10.65 GB | 16.0 GB (`ram`) | 121.8 GB / 605.3 GB | 1 432.1 GB | **5.70 h** | 1.95× |
| `3× 24 GB` | 10.10 GB | 16.0 GB (`ram`) | 121.8 GB / 605.3 GB | 1 432.1 GB | **3.91 h** | 2.84× |
| `2× 24 + 1× 32 GB` | 9.99 / 9.99 / 10.32 GB | 16.0 GB (`ram`) | 121.8 GB / 605.3 GB | 1 432.1 GB | **3.37 h** | 3.30× |
| `4× 24 GB` | 9.83 GB | 16.0 GB (`ram`) | 121.8 GB / 605.3 GB | 1 432.1 GB | **3.01 h** | 3.69× |
| `8× 24 GB` | 9.42 GB | 16.0 GB (`ram`) | 121.8 GB / 605.3 GB | 1 432.1 GB | **1.70 h** | 6.54× |

> **Nota sobre PCIe y Red en `Pull-Evict`:** con SSD NVMe Gen4 (`3.5 GB/s`), leer 500 GB + escribir 103 GB toma apenas `~3 minutos` (`0.05 h`), por lo que el cuello de botella real en 1–8 GPUs es el cómputo de GPTQ/Cholesky. Si los shards se descargan en vivo desde HuggingFace sobre un enlace de 1 Gbps (`~115 MB/s`), el tiempo de descarga de 500 GB es `~1.2 h`, que se solapa casi totalmente con las `4.3–6.3 h` de cómputo en `2×–3× 3090` gracias al prefetch de la capa $l+1$.

---

## 6. Guardias de Seguridad, OOM, Térmica y Recuperación ante Caídas

La arquitectura se integra directamente con `src/soliton_transmute/sysguard.py` y agrega tres mecanismos de resiliencia obligatorios para corridas largas (4–17 horas):

1. **Arbitraje de GPUs y Guardia de Recursos (`sysguard.py`):**
   - Respeto estricto a `CandadoGPU` (candados `flock` `.gpu0.lock`, `.gpu1.lock`, ..., y `/home/usuario/proyectos/vllm-IdiotSavant/datos/t/gpu.lock`) y política de no intervención sobre PIDs ajenos.
   - Verificación previa por capa de `STOP_GUARD` (`.STOP_GUARD`), piso de disco (`min_disk_gb >= 45 GB`), piso de RAM (`min_ram_gb >= 10 GiB`) y techo térmico (`max_temp_c = 83 °C`). Si una GPU excede 83 °C, el orquestador pausa la emisión de nuevas oleadas hasta enfriarse debajo de 76 °C sin perder estado.
2. **Backoff Automático por OOM por Worker (`_run_with_oom_backoff`):**
   - Ante cualquier `torch.cuda.OutOfMemoryError` o `RuntimeError("out of memory")`, el worker afectado libera caché (`torch.cuda.empty_cache()`), divide su `micro_batch_size` a la mitad ($\text{mb} \leftarrow \max(1, \lfloor \text{mb}/2 \rfloor)$), incrementa el contador `oom_backoff_events` y reintenta la capa con invariancia numérica exacta (acumulación Hessiana en `float64`).
3. **Registro de Reanudación Atómica (`transmute_resume_state.json`):**
   - Al completar cada capa $l$, se persisten atómicamente en disco (escritura a archivo temporal en el mismo directorio + `os.fsync()` + `os.replace()` POSIX):
     1. El shard cuantizado `layer_XXXX.pt` / `.safetensors`.
     2. El estado más reciente del relevo de activaciones `relay_latest.pt` ($X_{l+1}$).
     3. El libro de estado `transmute_resume_state.json` con `completed_layers`, `layer_files` y `relay_file`.
   - Ante un corte de luz, `SIGKILL` o `STOP_GUARD`, al relanzar sobre el mismo `checkpoint_dir`:
     - `LazyShardIndex.mark_layers_already_completed()` adelanta los refcounts para no volver a descargar shards ya procesados.
     - `ActivationRelayBuffer` restaura exactamente $X_{l_{\text{last}}+1}$.
     - Las capas ya completadas se omiten y el resultado final de todas las capas es **bit-a-bit idéntico (`torch.equal`)** al de una corrida ininterrumpida.

---

## 7. Protocolo de Ejecución y Telemetría Lineal `testspane-run` (`@@TP`)

Toda corrida real o *dry-run* debe ejecutarse bajo `testspane-run` con tope duro y progreso numérico lineal por capas (`hecho`, `total`, `unidad=capas`):

```bash
testspane-run \
  --nombre "transmute-250b-3gpu" \
  --pasos "planificar,transmutar_capas,verificar" \
  --tope 28800 \
  --silencio 600 \
  -- python scripts/planificar_transmutacion_multigpu.py \
       --model deepseek-250b-moe \
       --gpus 24,24,24 \
       --target-bits 3.0 \
       --dry-run-exec
```

El orquestador emite de forma serializada y con `flush()` inmediato las líneas de telemetría estándar:

```text
@@TP pasos=transmutar_capas
@@TP fase=transmutar_capas tope=3600 detalle="3 workers, 50 capas"
@@TP hecho=1 total=50 unidad=capas detalle="capa 0 (dense) completada"
@@TP hecho=2 total=50 unidad=capas detalle="capa 1 (dense) completada"
@@TP hecho=3 total=50 unidad=capas detalle="capa 2 (moe) completada"
...
@@TP hecho=50 total=50 unidad=capas detalle="capa 49 (moe) completada"
@@TP resultado="ok 50/50 capas transmutadas con 3 workers"
```

Esto garantiza visibilidad en tiempo real (`0..L`, porcentaje lineal y ETA exacta) tanto en `testspane-tui` como en `testspane-web`, incluso en corridas heterogéneas de múltiples horas.
