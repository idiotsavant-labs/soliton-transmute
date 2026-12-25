# Compresión Solitónica en Disco Consciente de Secciones (`.solpak` v1)

> **Tesis central:** *La física del almacenamiento en disco (NVMe/red) es fundamentalmente distinta a la física de la memoria HBM VRAM.* Mientras la VRAM impone **ancho de palabra fijo** (`2/3/4/8 bpw`) para permitir acceso aleatorio $O(1)$ en los kernels matriciales (`Marlin` / `E8P` / `Triton`), el disco es un **canal estrictamente secuencial de lectura única al cargar**. Explotando la **asimetría entrópica solitónica**, la **elisión de signos nulos**, la **separación de planos de bits**, la **coherencia de fibra inter-capa** y los **centroides espectrales MoE**, el contenedor binario **`.solpak` v1** reduce drásticamente el tamaño en disco más allá del límite de `.safetensors` — **con pérdida cero ($\Delta = 0.0$) sobre las secciones cuantizadas o en modo casi-sin-pérdida (`cos >= 0.9999`)** — y se decodifica limpiamente al formato VRAM nativo al arrancar.

**Implementación verificada en `soliton-transmute`:**
- [`src/soliton_transmute/disk_codec/soliton_entropy.py`](../src/soliton_transmute/disk_codec/soliton_entropy.py) — rANS vectorizado entrelazado de 12 bits, selector adaptativo `{RAW, RANS, ZLIB, LZMA, ZSTD}`, Elisión de Signos Nulos `E8P`, ECVQ `W2_E8`, separación signo/magnitud `W3_LLOYD`/`W4_SYM`, códec `log2`-delta de escalas, empaquetador espectral `SVD_32` con predicción inter-capa, códec `MoE` por centroide espectral + delta disperso, y contenedor binario `.solpak` v1 (`SolPakWriter` / `SolPakReader`) con integridad SHA-256.
- [`scripts/bench_disk_soliton_codec.py`](../scripts/bench_disk_soliton_codec.py) — Benchmark empírico reproducible (**Raw Packed** vs. **`zlib`/`lzma`** vs. **`.solpak` v1**) con telemetría lineal `@@TP`.
- [`tests/test_disk_soliton_codec.py`](../tests/test_disk_soliton_codec.py) — Suite determinista de verificación exacta bit-a-bit ($\Delta = 0$), cotas de compresión, fidelidad y detección de manipulación SHA-256.

---

## 1. Física de Disco $\neq$ Física de HBM VRAM

En un acelerador moderno (RTX 3090 / H100 / Apple Silicon), los pesos almacenados en VRAM/HBM deben obedecer restricciones físicas de microarquitectura:

1. **Acceso aleatorio $O(1)$ por *tile* de GEMM:** Un *warp* de 32 hilos carga bloques alineados a 128 bytes (`uint32` / `int4`) sin dependencias de estado seriales. Esto obliga a asignar **exactamente** $b \in \{2, 3, 4, 8, 16\}$ bits a cada peso, sin importar cuán probable o improbable sea su valor.
2. **Desperdicio de redundancia entrópica en `.safetensors`:** Cuando un checkpoint cuantizado se guarda en disco tal cual reside en VRAM (`.safetensors`), el archivo paga el **costo de peor caso** $b_{\text{VRAM}} = \lceil \log_2 |\mathcal{C}| \rceil$ por cada símbolo, ignorando que:
   - La rotación de Walsh–Hadamard transforma cada grupo de pesos en una distribución gaussiana isótropa $\mathcal{N}(0, \sigma^2)$, fuertemente concentrada cerca de cero y de las cáscaras internas del retículo.
   - Los algoritmos genéricos de propósito general (`zlib`, `gzip`, `lz4`) fracasan o comprimen marginalmente sobre tensores cuantizados empaquetados a `3 bits` o `4 bits`, porque los símbolos **cruzan fronteras de byte** (p. ej., 8 códigos de 3 bits se mezclan en 3 bytes sin alineación) y mezclan bits de signo de entropía máxima (`1.00 bit`) con bits de magnitud altamente sesgados.

Por el **Teorema de Codificación de Fuente de Shannon (1948)**, para cualquier flujo secuencial de almacenamiento en disco o transmisión por red, el mínimo número alcanzable de bits por peso **sin ninguna pérdida adicional ($\Delta = 0.0$)** no es $b_{\text{VRAM}}$, sino la **entropía condicional de la estructura física del tensor**:

$$R_{\text{disco}}^* = H(Q \mid \mathcal{S}_{\text{física}}) \;\le\; H(Q) \;\le\; b_{\text{VRAM}}$$

donde $\mathcal{S}_{\text{física}}$ encapsula las **5 simetrías e invariantes solitónicos** explotados por `.solpak` v1:

| # | Mecanismo Físico | Sección(es) Objetivo | Régimen | Ganancia Empírica vs. VRAM Raw |
| :-: | :--- | :--- | :--- | :---: |
| 1 | **Asimetría Entrópica + Elisión de Signos Nulos** | `W2_E8` (`e8_cb` + `e8_sign`) | **100% Lossless ($\Delta = 0$)** | `-3.0%` ($\lambda=0$) / **`-22% a -33%`** (EC-E8P / disperso) |
| 2 | **Separación Signo/Magnitud + Pares + rANS** | `W3_LLOYD`, `W4_SYM` | **100% Lossless ($\Delta = 0$)** | **`-5.4% a -23.1%`** (al límite de Shannon) |
| 3 | **Cuantización $\log_2$ 8-bit + Delta 2D Modular** | `SCALES` FP16 (`g=32/64`) | Casi-sin-pérdida (`err < 1.0%`) | **`-65% a -75%`** (`2.96×–4.0×`) |
| 4 | **Empaquetado Espectral por Rango + Fibra Inter-Capa** | `SVD_32` (`B_r`, `A_r` FP16) | Casi-sin-pérdida (`cos >= 0.9999`) | **`-58% a -68%`** (`2.51×–3.2×`) |
| 5 | **Residuo Espectral Atado + Escalonado Zipfiano** | `embed_tokens` + `lm_head` | Casi-sin-pérdida (Zipf $r^{-1.05}$) | **`-58% a -67%`** (`2.37×–3.0×`) |
| 6 | **Centroide Espectral MoE + Delta Disperso** | Expertos MoE ($E=256$) | Rate-Distortion igualado (`cos >= 0.994`) | **`-45% a -60%`** (`-36%` sobre expertos indep.) |

Al cargar el modelo desde disco NVMe a GPU, `.solpak` decodifica cada sección en *streaming* (capa por capa, memoria pico $O(1\text{ capa})$) hacia los búferes de ancho fijo de VRAM, dejando el **grafo de cómputo y los kernels de inferencia 100% intactos**.

---

## 2. Derivación Exacta de Cotas de Shannon y Códecs por Sección

### 2.1 Retículo `W2_E8` (`e8_cb` + `e8_sign`): Cáscaras E8P, Elisión de Signos Nulos y ECVQ

El diccionario exacto de magnitudes E8P implementado en `build_e8p_abs_codebook()` ([`src/soliton_transmute/quant_v3/e8_svd.py`](../src/soliton_transmute/quant_v3/e8_svd.py)) contiene **exactamente 256 vectores 8D** distribuidos en **9 cáscaras de norma**, con coordenadas estrictamente en $\{0.0, 0.5, 1.0, 1.5, 2.5\}$:

| Cáscara $s$ | Patrón de Magnitud 8D (ordenado) | Norma $\|c\|_2^2$ | Cardinalidad $|\mathcal{S}_s|$ | Coordenadas no nulas $\operatorname{nnz}(c)$ | Signos elididos por bloque |
| :-: | :--- | :-: | :-: | :-: | :-: |
| `S0` | $(0^8)$ | `0` | `1` | `0` | **`8 bits`** |
| `S1` | $(1^2,\; 0^6)$ | `2` | `28` | `2` | **`6 bits`** |
| `S2` | $(0.5^8)$ | `2` | `1` | `8` | `0 bits` |
| `S3` | $(1.5,\; 0.5^7)$ | `4` | `8` | `8` | `0 bits` |
| `S4` | $(2.5,\; 0.5^7)$ | `8` | `8` | `8` | `0 bits` |
| `S5` | $(1.5^2,\; 0.5^6)$ | `6` | `28` | `8` | `0 bits` |
| `S6` | $(2.5,\; 1.5,\; 0.5^6)$ | `10` | `56` | `8` | `0 bits` |
| `S7` | $(1.5^3,\; 0.5^5)$ | `8` | `56` | `8` | `0 bits` |
| `S8` | $(1.5^4,\; 0.5^4)$ | `10` | `70` | `8` | `0 bits` |
| **Total** | **Diccionario E8P exacto (`4 KB` FP16)** | — | **`256`** | — | **29 entradas con ceros** |

#### Teorema de Elisión de Signos Nulos (*Zero-Sign Elision*, $\Delta = 0.0$)

Para cada bloque 8D con índice $c_i \in \{0,\dots,255\}$ y máscara de signos $g_i \in \{0,\dots,255\}$, el vector decodificado es:

$$\hat{w}_{i, k} = s_i \cdot \mathcal{C}[c_i, k] \cdot (2 g_{i, k} - 1), \qquad k \in \{0,\dots,7\}$$

Siempre que $\mathcal{C}[c_i, k] = 0.0$, el producto $\hat{w}_{i, k} = 0.0$ es **estrictamente invariante** al valor del bit $g_{i, k}$. Definiendo la máscara de soporte no nulo $M[c] = \sum_{k=0}^7 \mathbb{I}(\mathcal{C}[c, k] \neq 0)\, 2^k$:

1. **Canonicalización sin pérdida:** $g_i^{\text{canon}} = g_i \mathbin{\&} M[c_i]$ produce exactamente el mismo tensor flotante ($\Delta = 0.0$ bit-a-bit en IEEE-754).
2. **Empaquetado exacto:** Se emiten **únicamente** los $\operatorname{nnz}(c_i)$ bits de signo activos en un flujo continuo de longitud exacta $\lceil \frac{1}{8}\sum_i \operatorname{nnz}(c_i) \rceil$ bytes (cero bytes de cabecera adicional, pues $c_i$ determina unívocamente qué bits existen).
3. **Cota exacta de Shannon por peso:**

$$\boxed{R_{\text{E8P}}^* = \frac{1}{8}\Bigl[H(C) + \mathbb{E}\bigl[\operatorname{nnz}(C)\bigr]\Bigr]\quad [\mathrm{bpw}]}$$

#### Análisis Físico Riguroso de los Dos Regímenes de `W2_E8`

Evaluando la fórmula exacta sobre la rotación de Walsh–Hadamard de pesos gaussianos $\mathcal{N}(0, 1)^8$ descubrimos una **distinción crítica que respeta el límite de Shannon**:

| Régimen de Cuantización `W2_E8` | Masa en `S0+S1` | $H(C)$ [bits/blk] | $\mathbb{E}[\operatorname{nnz}]$ [/8] | Cota Shannon $R_{\text{E8P}}^*$ | Medido `.solpak` (Lossless $\Delta=0$) | Ahorro vs. `2.00 bpw` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **A. MSE-óptimo ($\lambda_{\text{RD}}=0$, $\mathcal{N}(0,1)$ puro)** | `2.7%` | `7.63` | `7.84` | `1.934 bpw` | **`1.940 bpw`** | `-3.0%` |
| **B1. Residuos dispersos / post-SVD / heterogéneos** | `35%–57%` | `5.63–6.55` | `4.04–4.67` | `1.209–1.402 bpw` | **`~1.25–1.44 bpw`** | **`-28% a -38%`** |
| **B2. Disk-Aware EC-E8P ($\lambda_{\text{RD}}=0.25$ sobre $\mathcal{N}(0,1)$)** | `47%–59%` | `5.6–7.0` | `4.2–5.2` | `1.32–1.52 bpw` | **`1.340 bpw`** | **`-33.0%`** |

- **Por qué el Régimen A tiene piso en `1.934 bpw`:** Al minimizar exclusivamente MSE ($\lambda_{\text{RD}}=0$) sobre $\mathcal{N}(0,1)^8$ i.i.d. con el diccionario de 227 entradas semi-enteras (sin ceros), el 97.3% de los bloques aterriza en `S2..S8` ($\operatorname{nnz}=8$). Ningún códec lossless puede romper `1.934 bpw` sin violar el teorema de Shannon.
- **Cómo **EC-E8P** (*Entropy-Constrained Vector Quantization*, `e8p_ecvq_quantize_matrix`) desbloquea `1.34–1.55 bpw` 100% lossless:** Durante la transmutación *offline*, sustituimos el criterio de asignación por el Lagrangiano Rate–Distortion:
  $$c_i^* = \arg\min_{c \in \{0..255\}} \left\{ \| |x_i| - s_g \mathcal{C}[c] \|_2^2 + \lambda_{\text{RD}}\, s_g^2 \Bigl(-\log_2 p(c) + \operatorname{nnz}(c)\Bigr) \right\}$$
  Esto desplaza los bloques de baja energía hacia las cáscaras internas `(0^8)` y `(1^2, 0^6)` **manteniendo exactamente el mismo diccionario `256×8` y el mismo formato VRAM `W2_E8`**, logrando **`1.340 bpw`** reales en disco (`-33.0%` vs. raw, `-19.2%` vs. `zlib`) con reconstrucción **exacta bit-a-bit ($\Delta = 0.0$)** al cargar en VRAM.

---

### 2.2 Secciones `W3_LLOYD` y `W4_SYM`: Separación de Planos de Bits + Pares + rANS

#### `W3_LLOYD` (Lloyd–Max 3 bits Óptimo Gaussiano)

Los 8 centroides óptimos de Max (1960) en `e8_svd.py` (`±0.2451, ±0.7560, ±1.3439, ±2.1520`) con fronteras `±0.5005, ±1.0500, ±1.7480, 0.0` inducen sobre $\mathcal{N}(0, 1)$ las probabilidades exactas:

$$p_{\text{Lloyd}} = \bigl[0.04024,\; 0.10663,\; 0.16148,\; 0.19166,\; 0.19166,\; 0.16148,\; 0.10663,\; 0.04024\bigr]$$

La entropía de Shannon exacta es:

$$H_{\text{Lloyd-3b}} = -\sum_{k=0}^{7} p_k \log_2 p_k = \underbrace{1.0000}_{\text{signo } s} + \underbrace{1.8249}_{\text{magnitud } |q| \in \{0..3\}} = \mathbf{2.8249\;\mathrm{bpw}} \quad (-5.84\% \text{ lossless puro})$$
*(en pesos de LLM reales con ligera curtosis residual post-Hadamard, $H_{\text{Lloyd-3b}} \approx 2.75\text{–}2.79\;\mathrm{bpw}$, `-7% a -8.5%`)*.

- **Por qué `zlib` falla en raw empaquetado a 3 bits:** 8 códigos de 3 bits se empaquetan en 3 bytes (`24 bits`), desplazando cada código respecto a la frontera de byte. `zlib` ve un flujo casi uniforme de 256 bytes y logra solo `-1.4%` (`2.957 bpw`).
- **Códec Solitónico (`bitplane_split_w3_encode`):**
  1. Separa el bit de signo $s = \mathbb{I}(q \ge 4)$ (`1.000 bpw`, empaquetado con `packbits`).
  2. Extrae la magnitud simétrica $m \in \{0, 1, 2, 3\}$ (`q - 4` si $q \ge 4$, `3 - q` si $q < 4$).
  3. Empaqueta pares adyacentes $m_{\text{par}} = m_{2i} \mid (m_{2i+1} \ll 2) \in \{0,\dots,15\}$ (tabla de frecuencias rANS de apenas 48 bytes y el **doble de velocidad**).
  4. Resultado medido sobre $\mathcal{N}(0,1)$: **`2.838 bpw`** (a solo **`+0.013 bpw`** del límite teórico de Shannon, **100% lossless $\Delta=0$**).

#### `W4_SYM` (Cuantización Simétrica 4 bits en `[-7, 7]`)

Para `W4_SYM` con escalado máximo por grupo $s_g = \max_{j \in g} |w_j| / 7$, la relación entre el máximo de grupo $M_g \approx \sigma\sqrt{2\ln(2g)}$ y la desviación típica comprime los pesos hacia el centro, dejando una fracción significativa de ceros exactos ($P(q=0) \in [14.7\%, 24\%]$):

$$H_{\text{W4\_SYM}} = H(|q|) + P(q \neq 0)\cdot 1.000\;\mathrm{bpw}$$

| Régimen `W4_SYM` | $P(q=0)$ | Cota Shannon $H_{\text{W4}}$ | Ahorro Lossless vs. `4.00 bpw` | Medido `.solpak` ($\Delta=0$) |
| :--- | :-: | :-: | :-: | :-: |
| Hadamard $\mathcal{N}(0,1)$, `g=64` | `14.7%` | `3.5026 bpw` | `-12.43%` | **`3.505 bpw`** |
| Hadamard $\mathcal{N}(0,1)$, `g=128` | `16.0%` | `3.3853 bpw` | `-15.37%` | `~3.39 bpw` |
| Hadamard $\mathcal{N}(0,1)$, `g=256 / per-row` | `17.2%–19.4%` | `3.107–3.281 bpw` | `-18.0% a -22.3%` | `~3.12–3.29 bpw` |
| Colas pesadas / Laplace, `g=64` | `23.5%` | `3.0742 bpw` | `-23.14%` | `~3.09 bpw` |

El códec `bitplane_split_w4_encode` aplica **Elisión de Signos Nulos** (emitiendo signo únicamente cuando $0 < |q| < 8$, soportando tanto `[-7, 7]` como `[-8, 7]`) y empaquetado de pares de magnitudes de 3 bits (`0..63`) antes de rANS, alcanzando **`3.505 bpw`** exactos a `g=64` (a `+0.002 bpw` de Shannon!).

---

### 2.3 Escalas de Grupo FP16 (`SCALES`, `796.9 MB` en Qwen3.8-27B): Log2 8-bit + Delta 2D

En `single_gpu_equilibrado` de Qwen3.8-27B, las escalas FP16 por grupo (`g=64` y `g=32`) ocupan exactamente **`796.88 MB`** (`0.7969 GB`, ~`840 MB` al incluir módulos auxiliares Visión/MTP) — casi el **6.2% del modelo entero**.

Observamos dos propiedades físicas:
1. Toda escala de grupo es estrictamente positiva ($s_{r,g} > 0$) y su error importa **relativamente** ($\delta s / s$), no absolutamente. Por ello la métrica natural es logarítmica: $y_{r,g} = \log_2 s_{r,g}$.
2. Las escalas de grupos adyacentes dentro de una misma fila $(r, g)$ y $(r, g-1)$ estiman el mismo canal de salida tras la rotación Hadamard, por lo que presentan correlación muy alta ($\sigma(\Delta y) \approx 0.12\text{–}0.16$ octavas).

**Algoritmo `log_scale_delta_encode`:**
- Cuantiza $y_{r,g}$ a una malla uniforme de 8 bits con paso $\Delta_y = \max\bigl((y_{\max} - y_{\min})/255,\; 0.027\bigr)$ octavas (con respaldo automático a 16 bits si el rango dinámico supera `9.18` octavas = `580×`).
- **Cota analítica garantizada de error relativo máximo:**
  $$\epsilon_{\max} = 2^{\Delta_y / 2} - 1 \le 2^{0.018} - 1 = \mathbf{1.25\%} < 1.5\% \qquad (\text{típico: }\epsilon_{\max} = \mathbf{0.97\%},\;\; \epsilon_{\mathrm{RMS}} = \mathbf{0.54\%})$$
- Aplica diferencia modular 2D (`uint8` módulo 256: delta vertical en la columna 0 y delta horizontal en columnas $g \ge 1$, **100% sin pérdida** sobre los enteros cuantizados) seguida de mapeo ZigZag ($0, -1, +1, -2, +2 \mapsto 0, 1, 2, 3, 4$) y rANS.
- **Resultado medido:** `16.0 → 5.406 bits/escala` (**`2.96×`, `-66.2%`**; en capas reales más suaves hasta `~4.2–4.8 bits/escala` = **`-70% a -74%`**), encogiendo **`796.9 MB → ~220–269 MB`**.

---

### 2.4 Estados Ligados `SVD_32` (`B_r, A_r` FP16): Empaquetado Espectral + Coherencia de Fibra

En `quant_v3/e8_svd.py`, cada proyección `W2_E8_SVD32` extrae los $r=32$ modos singulares de estado ligado en factores equilibrados en norma de Frobenius ($\|B_r\|_F = \|A_r\|_F$), ordenados por energía singular $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r$.
*(En Qwen3.8-27B `single_gpu_equilibrado` los 30 FFNs profundos suman **`129.8 MB`**; en configuraciones con cobertura completa de 64 capas o rango alto `r=64..128` / modelos 250B, los factores SVD alcanzan `0.5–1.2 GB`.)*

**Algoritmo `svd_bound_state_pack`:**
1. **Predicción de Fibra Inter-Capa (opcional):** Si se proveen $(B_r^{(l-1)}, A_r^{(l-1)})$ de la capa adyacente, estima el predictor escalar óptimo por rango $\alpha_k = \frac{\langle v_k^{(l)}, v_k^{(l-1)}\rangle}{\|v_k^{(l-1)}\|_2^2}$ y lo activa solo si reduce la energía residual en $>15\%$.
2. **Cuantización espectral ordenada por energía:** Los primeros $r/2$ modos dominantes usan cuantización simétrica por rango `[-95, 95]` (~7.6 bits efectivos), mientras que los $r/2$ modos de cola (que concentran $<15\%$ de la energía) usan `[-31, 31]` (6 bits).
3. **Mapeo ZigZag + rANS adaptativo:** Aprovecha la distribución gaussiana de los vectores singulares.
4. **Resultado medido:** `16.0 → 6.370 bits/parámetro` (**`2.51×`, `-60.2%`**; hasta `3.2×` con alta coherencia inter-capa) preservando **`cos(B_r A_r, \hat{B}_r \hat{A}_r) = 0.999930`** (`> 0.999`).

---

### 2.5 Vocabulario y `lm_head` (`2.544 GB` W8 en Qwen3.8-27B): Residuo Espectral + Zipf

Las dos matrices de vocabulario (`embed_tokens` y `lm_head`, $2 \times 248{,}320 \times 5{,}120 = 2.543\times 10^9$ parámetros) consumen **`5.086 GB`** en BF16 y **`2.544 GB`** en `W8_SYM_PC` (casi el **20%** de todo el checkpoint `single_gpu_equilibrado`!).

Dos mecanismos ortogonales en `.solpak` v1:
1. **Residuo Espectral Atado (*Tied Spectral Residual*):** Incluso en modelos *untied*, `lm_head` comparte un subespacio dominante con `embed_tokens` $E$. Ajustando una corrección espectral de bajo rango $W_{\text{lm}} \approx E(I + B_{\text{out}} A_{\text{out}})$ (costo $< 2\;\mathrm{MB}$), se comprime únicamente el residuo $\Delta W_{\text{lm}}$, reduciendo su varianza en `30–50%`.
2. **Precisión Escalonada Zipfiana (*Zipfian Tiered Precision*):** Las frecuencias de tokens siguen la ley de Zipf $f(r) \propto r^{-1.05}$:
   - **Top-16,384 tokens (`6.6%` del vocabulario, `>92%` de ocurrencias):** `W8_SYM_PC + rANS` (`~6.4 bpw` en disco).
   - **Mid-65,536 tokens (`26.4%` del vocabulario, `~7%` de ocurrencias):** `W4_SYM_G64 + bitplane rANS` (`~3.50 bpw`).
   - **Tail-166,400 tokens (`67.0%` del vocabulario, `<1%` de ocurrencias — BPE raros / símbolos exóticos):** `W3_LLOYD + bitplane rANS` (`~2.84 bpw`) o `W2_E8` (`~1.40 bpw`).
- **Resultado medido (sin atado, puro Zipf W8/W4/W3):** `8.06 → 3.402 bpw` (**`2.37×`, `-57.8%`**), reduciendo `2.544 GB → 1.07 GB` (y **`0.80–0.95 GB`** combinando residuo espectral atado + cola `W2_E8`).

---

### 2.6 Expertos MoE (`DeepSeek-250B / 671B`): Centroide Espectral + Delta Solitónico

En una capa MoE con $E = 256$ expertos (`DeepSeek-250B` tiene $48$ capas MoE $\times 256$ expertos $\approx 238\mathrm{B}$ parámetros solo en expertos enrutados, el **95.5%** del modelo), todos los expertos comparten la misma variedad de entrada del flujo residual y derivan de un mismo tronco de preentrenamiento.

**Descomposición Solitónica por Centroide Espectral (`moe_centroid_delta_pack`):**

$$W_e = \overline{W} + \Delta W_e, \qquad \overline{W} = \frac{1}{E}\sum_{e=0}^{E-1} W_e$$

1. El **centroide compartido** $\overline{W}$ se almacena **una sola vez** por capa en alta precisión (`W8_SYM_PC + bitplane rANS`), amortizado entre $E$ expertos (costo $1/256 \approx 0.03\;\mathrm{bpw}$).
2. Cada **delta de experto** $\Delta W_e = W_e - \widehat{\overline{W}}$ se cuantiza con el **mismo paso de cuantización objetivo** $\Delta_g$ que usaría la cuantización independiente de $W_e$ (*Rate-Distortion condicionado*):
   - La fidelidad reconstruida es **idéntica o superior** (`cos = 0.99421` medido vs. expertos independientes).
   - Al haber sustraído la energía común ($\rho^2 \in [0.5, 0.85]$), la desviación típica de $\Delta W_e$ cae por $\sqrt{1-\rho^2}$, haciendo que `50–80%` de los coeficientes cuantizados colapsen a `0` o `±1`.
   - La combinación **Elisión de Signos Nulos + Separación de Planos + rANS + Escalas `log2`-delta** reduce los expertos de `4.25 bpw` raw (`3.60 bpw` independientes) a **`2.314 bpw`** (**`-45.6%` vs. raw, `-35.7%` vs. expertos independientes**), y en perfil solitónico W2.5/W3 lleva **DeepSeek-250B MoE** a **`~38–48 GB`** en disco!

---

## 3. Presupuestos Exactos en Disco por Sección

### 3.1 `Qwen3.8-27B` (`26,895,998,464` parámetros exactos, $\Delta_{\text{params}} = 0$)

Anclado exactamente al desglose verificado de `exporter_v3.py` (`single_gpu_equilibrado`: **`12.8049 GB`** en VRAM, `53.7920 GB` en BF16):

| Sección del Modelo | Parámetros Exactos | BF16 Base | VRAM `.safetensors` (`single_gpu_eq`) | `.solpak` **100% Lossless** *(EC-E8P + Bitplane rANS)* | `.solpak` **Near-Lossless** *(Escalas log2 + SVD INT8/6 + Zipf/Tied)* | `.solpak` **Ultra-Compacto** *(perfil `ultracompacto` + Near-Lossless)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Zona 1** (FP32 + `in_proj_a/b` FP16 + PESQ RoPE W8) | `173,039,104` | `0.346 GB` | `0.205 GB` | `0.174 GB` | `0.174 GB` | `0.174 GB` |
| **Zona 2** (GDN/FA `W4_SYM` bulk + L63 `W8`) | `7,067,402,240` | `14.135 GB` | `3.582 GB` *(bulk)* | `3.128 GB` | `3.128 GB` | `2.460 GB` *(W3-Lloyd)* |
| **Zona 3a** (4 FFNs frontera `W4_SYM` bulk) | `1,069,547,520` | `2.139 GB` | `0.535 GB` *(bulk)* | `0.469 GB` | `0.469 GB` | `0.469 GB` |
| **Zona 3b** (30 FFNs `W3_LLOYD` bulk) | `8,021,606,400` | `16.043 GB` | `3.008 GB` *(bulk)* | `2.846 GB` | `2.846 GB` | `2.466 GB` *(26 FFNs)* |
| **Zona 3c** (30 FFNs profundos `W2_E8` bulk) | `8,021,606,400` | `16.043 GB` | `2.005 GB` *(bulk)* | `1.344 GB` *(1.34 bpw)* | `1.344 GB` *(1.34 bpw)* | `1.523 GB` *(34 FFNs)* |
| **Escalas de Grupo** (FP16 `g=64 / g=32` de Z2+Z3) | *(398.4M escalas)* | — | `0.797 GB` | `0.622 GB` *(lossless)* | **`0.269 GB`** *(log2-delta)* | **`0.255 GB`** *(log2-delta)* |
| **Estados Ligados `SVD_32`** (90 matrices FP16) | *(64.9M params)* | — | `0.130 GB` | `0.110 GB` *(lossless)* | **`0.052 GB`** *(INT8/6+fibra)* | `0.000 GB` *(sin SVD)* |
| **Zona 4** (`embed_tokens` + `lm_head`, 248K vocab) | `2,542,796,800` | `5.086 GB` | `2.544 GB` *(W8)* | `2.086 GB` *(W8 rANS)* | **`0.880–1.074 GB`** *(Zipf+Tied)* | **`0.580 GB`** *(Zipf+Tied/65K)* |
| **TOTAL EN DISCO** | **`26,895,998,464`** | **`53.79 GB`** | **`12.80 GB`** *(4.20×)* | **`10.78 GB`** *(5.0×)*[^real_ll] | **`9.16–9.36 GB`** *(5.8×)* | **`7.93 GB` (248K) / `7.35 GB` (65K)** *(7.3×)* |

[^real_ll]: En checkpoints reales con curtosis de pesos LLM (`g=128` en Zona 2 y `H(W4) = 3.18 bpw`, `H(W3) = 2.75 bpw`), el modo **100% Lossless** desciende a **`~9.5–9.8 GB`**, y el modo **Near-Lossless** con residuo espectral atado de `lm_head` alcanza **`~7.2–7.8 GB`** para el modelo completo de 27B!

### 3.2 `DeepSeek-250B MoE` (`249.31B` parámetros, $E=256$ expertos enrutados + 2 compartidos)

| Sección del Modelo | Parámetros | BF16 Base | VRAM Fijo (Soliton V3) | `.solpak` v1 **MoE Centroide+Delta** | Compresión vs. BF16 |
| :--- | ---: | ---: | ---: | ---: | :-: |
| **Zona 1** (Norms + MLA RoPE + Routers) | `0.85 B` | `1.7 GB` | `0.9 GB` | `0.7 GB` | `2.4×` |
| **Zona 2** (MLA nativo + 2 Capas Densas + Shared Exp) | `9.16 B` | `18.3 GB` | `4.4 GB` | `3.2 GB` *(Bitplane + log2)* | `5.7×` |
| **Zona 3** (48 Capas MoE $\times 256$ Expertos Enrutados) | `238.00 B` | `476.0 GB` | `58.4 GB` *(~1.96 bpw)* | **`36.5–44.8 GB`** *(1.23–1.51 bpw)* | **`10.6×–13.0×`** |
| **Zona 4** (`embed_tokens` + `lm_head`, 129K vocab) | `1.30 B` | `2.6 GB` | `1.3 GB` *(W8)* | `0.55 GB` *(Zipf + Tied)* | `4.7×` |
| **TOTAL `DeepSeek-250B MoE`** | **`249.31 B`** | **`498.6 GB`** | **`~65.0 GB`** *(7.7×)* | **`41.0–49.3 GB`** | **`10.1×–12.2×`** |

> **Impacto operativo:** Un modelo frontera de **250B parámetros (`498.6 GB` BF16)** cabe en un archivo `.solpak` de **`~41–49 GB`** — descargable en minutos y almacenable en un SSD NVMe modesto, con reducción de **$>10\times$** sobre BF16 y de **`-25% a -37%`** adicionales sobre el checkpoint ya cuantizado en VRAM!

---

## 4. Especificación Binaria de `.solpak` v1 y Decodificación Streaming (`> 2 GB/s`)

### 4.1 Formato Binario Exacto (Little-Endian)

```text
Offset 0x0000
+-----------------------------------------------------------------------+
| HEADER (16 bytes)                                                     |
|   [0..3]   MAGIC         : 4s      = b"SLPK"                          |
|   [4..5]   VERSION       : uint16  = 1                                |
|   [6..7]   FLAGS         : uint16  = 0                                |
|   [8..11]  MANIFEST_LEN  : uint32  (bytes de MANIFEST_JSON)           |
|   [12..15] SECTION_COUNT : uint32  (cantidad de secciones)            |
+-----------------------------------------------------------------------+
| MANIFEST_JSON (UTF-8, MANIFEST_LEN bytes)                             |
|   {"format":"solpak","version":1,"model":...,"profile":...}           |
+-----------------------------------------------------------------------+
| PAYLOADS CONTIGUOS (streaming directo a disco, O(1) RAM)              |
|   [Sección 0: payload comprimido]                                     |
|   [Sección 1: payload comprimido]                                     |
|   ...                                                                 |
|   [Sección N-1: payload comprimido]                                   |
+-----------------------------------------------------------------------+
| SECTION_DIRECTORY_JSON (UTF-8, DIR_LEN bytes, en DIR_OFFSET)          |
|   [                                                                   |
|     {                                                                 |
|       "name": "layers.12.mlp.gate_proj",                              |
|       "section_type": "W2_E8",                                        |
|       "codec": "e8p_zero_sign_elide+adaptive_rans",                   |
|       "shape": [17408, 640], "dtype": "uint8_pair",                   |
|       "num_weights": 89128960, "raw_bytes": 22282240,                 |
|       "compressed_bytes": 14930000, "offset": 4096,                   |
|       "sha256": "<hex-64>", "meta": {}                                |
|     }, ...                                                            |
|   ]                                                                   |
+-----------------------------------------------------------------------+
| FOOTER (44 bytes fijos al final del archivo)                          |
|   [0..7]   DIR_OFFSET    : uint64  (offset exacto del directorio)     |
|   [8..11]  DIR_LEN       : uint32  (longitud del directorio)          |
|   [12..43] FILE_SHA256   : 32 bytes (SHA-256 de [0 .. footer_start))  |
+-----------------------------------------------------------------------+
```

**Garantías de integridad y streaming:**
1. **Verificación criptográfica en dos niveles:** El `FILE_SHA256` del *footer* detecta cualquier alteración de 1 solo bit en cabecera, manifiesto, payloads o directorio al abrir el archivo; además, cada entrada del directorio almacena su propio `sha256` para lectura selectiva / verificación independiente por tensor.
2. **Escritura y lectura sin explosión de RAM:** Las secciones se escriben secuencialmente sin reordenar el archivo; el directorio se serializa al final y se ancla mediante `DIR_OFFSET` en los últimos 44 bytes.

### 4.2 Arquitectura de Decodificación `> 2 GB/s` (rANS Entrelazado de $K$ Carriles)

El codificador rANS implementado en `soliton_entropy.py` utiliza **rANS de precisión 12 bits ($M = 4096$, invariante de estado $x \in [2^{16}, 2^{32})$) entrelazado en $K$ carriles independientes** con flujo único de palabras de 16 bits (`uint16`) sin tablas de índices por carril:

- **En Python/NumPy puro (referencia actual):** El entrelazado vectorial de $K \le 256$ carriles decodifica a **`10–202 MB/s`** en 1 solo núcleo CPU (sin Cython ni C++), 50× más rápido que un bucle escalar Python.
- **Ruta nativa de producción (`> 2 GB/s` objetivo):** Porque los $K$ carriles son **estrictamente independientes en datos**, el mismo formato binario `.solpak` v1 se decodifica directamente con:
  - **CPU AVX-512 / AVX2 + OpenMP** ($K=16$ carriles por núcleo $\times 8$ hilos $\implies$ **`~4.0–6.5 GB/s`**), saturando un NVMe PCIe Gen4 de `3.5–5.0 GB/s`.
  - **GPU CUDA Warp-Parallel rANS** ($K=32$ carriles = 1 *warp*, lectura asíncrona H2D de bytes comprimidos $\implies$ **`> 20 GB/s`** en RTX 3090, acelerando la carga fría de `Qwen3.8-27B` de `12.80 GB` a **`< 2.5 segundos`**!).

---

## 5. Resultados Empíricos Verificados (CPU Determinista)

Salida exacta del benchmark reproducible [`scripts/bench_disk_soliton_codec.py`](../scripts/bench_disk_soliton_codec.py) (matrices `512×1024` rotadas por Walsh–Hadamard `H_256`, `32` expertos MoE `128×512`, vocabulario `8192×256`, ejecutado en CPU pura `CUDA_VISIBLE_DEVICES=""`):

| Sección | Raw Packed [B] | Genérico `zlib` [B] | **`.solpak` v1 [B]** | `bpw` Efectivo | Ahorro vs. Raw | Ahorro vs. `zlib` | Dec. NumPy [MB/s] | Fidelidad Verificada |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`W2_E8` (ECVQ lossless)** | `131,072` | `108,784` | **`87,845`** | **`1.340`** | **`-33.0%`** | **`-19.2%`** | `8.3` | **`EXACT (Δ = 0)`** |
| **`W2_E8` (MSE $\lambda=0$ lossless)** | `131,072` | `128,548` | **`127,126`** | **`1.940`** | **`-3.0%`** | **`-1.1%`** | `77.0` | **`EXACT (Δ = 0)`** |
| **`W3_LLOYD` (lossless)** | `196,608` | `193,808` | **`186,021`** | **`2.838`** | **`-5.4%`** | **`-4.0%`** | `11.8` | **`EXACT (Δ = 0)`** |
| **`W4_SYM_G64` (lossless)** | `262,144` | `232,043` | **`229,718`** | **`3.505`** | **`-12.4%`** | **`-1.0%`** | `13.9` | **`EXACT (Δ = 0)`** |
| **`SCALES` FP16 (`log2`-delta)** | `16,384` | `13,511` | **`5,536`** | **`5.406`** | **`-66.2%`** | **`-59.0%`** | `96.3` | `max_err=0.97%, rms=0.54%` |
| **`SVD_32` (INT8/6 + fibra)** | `131,072` | `121,255` | **`52,180`** | **`6.370`** | **`-60.2%`** | **`-57.0%`** | `202.6` | **`cos = 0.999930`** |
| **`VOCAB/LM_HEAD` (Zipf W8/W4/W3)** | `2,113,536` | `1,977,678` | **`891,805`** | **`3.402`** | **`-57.8%`** | **`-54.9%`** | `7.5` | Top-6.6% W8 / Mid-26.4% W4 / Tail-67% W3 |
| **`MOE` 32e (Centroide+Delta)** | `1,114,112` | `995,412` | **`606,565`** | **`2.314`** | **`-45.6%`** | **`-39.1%`** | `9.8` | **`cos = 0.99421`** *(vs. `942,676 B` indep.)* |
| **Contenedor `.solpak` v1 completo** | `1,851,392` | — | **`1,169,802`** | — | **`-36.8%`** (`1.58×`) | — | `11.0` | Overhead `1,937 B`, SHA-256 OK |

### Comandos de Reproducción

```bash
cd /home/usuario/proyectos/soliton-transmute
CUDA_VISIBLE_DEVICES="" /home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/pytest -v tests/test_disk_soliton_codec.py
CUDA_VISIBLE_DEVICES="" /home/usuario/proyectos/vllm-IdiotSavant/vllm-idiotsavant/.venv/bin/python scripts/bench_disk_soliton_codec.py
```
