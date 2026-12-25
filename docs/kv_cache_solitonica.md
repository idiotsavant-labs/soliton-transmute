# Optimización Solitónica de la KV Cache: Derivación Matemática, 7 Sistemas Apilables y Presupuestos de VRAM

> **Fecha:** 2026-12-25  
> **Repositorios objetivo:** `/home/usuario/proyectos/soliton-transmute` y `/home/usuario/proyectos/vllm-IdiotSavant/wt/qwen3.8-27b-fiber`  
> **Arquitectura de referencia:** `Qwen3.8-27B` (`Qwen3_5ForConditionalGeneration` / `SolitonCoreForCausalLM`: `48` capas GDN + `16` estaciones Full Attention `3:1`, `H_q = 24`, `H_kv = 4`, `d_h = 256` = `64` dims MRoPE + `192` dims NoPE), con generalización directa a modelos GQA, MLA y arquitecturas híbridas frontera (`Qwen4`, `DeepSeek-V4/V4.1`, `GLM-5.3/5.4`, `Mistral-Large-3`, `Gemma-4`).  
> **Estado:** Documento base para auditoría técnica y diseño de código/tests por revisor `Gemini Carbon (High)`.

---

## 1. Formulación Física y Matemática de la KV Cache

### 1.1 Descomposición Fase $\oplus$ Envolvente $\oplus$ Valor

En una estación de *Full Attention* (capas $\ell \in \{3, 7, 11, \dots, 63\}$ en `Qwen3.8-27B`), la lectura de memoria sobre el prefijo $j \in \{1, \dots, t\}$ está dada por el operador no lineal softmax:

$$o_t = \sum_{j=1}^{t} p_{t,j}\, v_j, \qquad p_{t,j} = \frac{\exp\!\left(s_{t,j}\right)}{Z_t}, \qquad s_{t,j} = \frac{\langle q_t \mid k_j \rangle}{\sqrt{d_h}}, \qquad Z_t = \sum_{j=1}^{t} \exp\!\left(s_{t,j}\right)$$

En arquitecturas con rotación parcial de posición (MRoPE / RoPE parcial sobre $d_r$ dimensiones y envolvente invariante a fase NoPE sobre $d_n = d_h - d_r$ dimensiones; en `Qwen3.8-27B`: $d_r = 64$ `[25%]`, $d_n = 192$ `[75%]`, $d_h = 256$), el producto interno se escinde **exactamente** en dos sectores ortogonales:

$$\langle q_t \mid k_j \rangle = \underbrace{\operatorname{Re}\!\sum_{m=1}^{d_r/2} \hat{q}_{t,m}^* \, \hat{k}_{j,m} \, e^{i\,\omega_m (t - j)}}_{\text{Sector de Fase (paquete de onda 1D/3D MRoPE)}} \;+\; \underbrace{\langle q_t^{\mathrm{NoPE}} \mid k_j^{\mathrm{NoPE}} \rangle}_{\text{Sector de Envolvente (amplitud semántica)}}$$

donde $\hat{q}_{t,m}, \hat{k}_{j,m} \in \mathbb{C}$ son los pares complejos de coordenadas rotatorias pre-RoPE y $\omega_m$ son las frecuencias espaciales/temporales.

### 1.2 Diagnóstico Solitónico: Por qué la KV Cache Estándar Desperdicia 90–99% de Memoria y Ancho de Banda

Una KV cache BF16/FP16 estándar almacena todos los $t$ tokens como muestras crudas en el **dominio del tiempo** ($K, V \in \mathbb{R}^{t \times H_{\mathrm{kv}} \times d_h}$) asignando los mismos 16 bits por escalar a cuatro fenómenos con física y entropía radicalmente distintas:

1. **Asimetría Fase vs. Envolvente:** una perturbación de cuantización $\Delta\theta \approx 0.05\text{ rad}$ en el sector rotatorio $d_r = 64$ produce errores de fase acumulativos que degradan razonamiento espacial 3D (`BabyVision`/`MathVision`) y recuperación posicional (`NIAH`). En cambio, la envolvente `K_nope` ($d_n = 192$) y los valores `V` ($d_h = 256$) son estadísticamente robustos a compresión de subespacio + 3–4 bits tras deslocalización ortogonal.
2. **Baja dimensionalidad conjunta de la envolvente $[K_{\mathrm{nope}}; V]$:** las matrices de proyección $W_{k,\mathrm{nope}}$ y $W_v$ actúan sobre el mismo flujo residual $x_t$ y exhiben un espectro de valores singulares rápidamente decreciente (verificado empíricamente en nuestro export de `Qwen3.8-27B`: $c_{kv} = 768$ retiene **`99,40%`** de la energía conjunta sobre $4 \times 192 + 4 \times 256 = 1792$ dimensiones).
3. **Separación Espectro Discreto (Solitones) vs. Espectro Continuo (Radiación):** en la analogía de *Inverse Scattering Transform* (Zakharov–Shabat / Baik–Ben Arous–Péché BBP), solo un pequeño conjunto de tokens de alta energía de innovación (sinks, entidades, definiciones, variables de código, reglas del prompt, agujas de NIAH) constituyen **modos ligados discretos ("solitones")** que requieren retención exacta. El 85–95% restante es **radiación dispersiva** cuya contribución agregada al softmax puede comprimirse en un estado recurrente de tamaño $O(1)$ o fusionarse elásticamente.
4. **Redundancia estructural y de profundidad:** en un modelo híbrido `3× GDN : 1× Full Attention`, las 48 capas GDN ya mantienen un estado recurrente FP32 de `144 MiB` constantes a través de toda la secuencia. La función física primordial de las 16 estaciones Full Attention es rescatar los modos ligados que saturan el límite de rango $d_k = 128$ de GDN, con longitudes de coherencia crecientes desde **Zona I** (local/sintáctica) hacia **Zona II** (global) y **Zona III** (síntesis final).

### 1.3 Presupuesto Base Exacto Byte-a-Byte (`Qwen3.8-27B`)

Parámetros exactos de las estaciones Full Attention en `Qwen3.8-27B`:
- $L_{\mathrm{FA}} = 16$ capas (`L3, L7, L11, ..., L63`)
- $H_{\mathrm{kv}} = 4$ cabezas KV, $d_h = 256$ (`d_r = 64` MRoPE, `d_n = 192` NoPE)
- Número de token-capas a longitud $T$: $N_{\mathrm{TL}}(T) = L_{\mathrm{FA}} \cdot T$:
  - $T = 32{,}768 \implies 524{,}288$ token-capas
  - $T = 131{,}072 \implies 2{,}097{,}152$ token-capas
  - $T = 262{,}144 \implies 4{,}194{,}304$ token-capas
  - $T = 1{,}048{,}576 \implies 16{,}777{,}216$ token-capas

**Baseline BF16:**
$$B_{\mathrm{BF16}} = 2 \cdot H_{\mathrm{kv}} \cdot d_h \cdot 2\text{ B} = 2 \cdot 4 \cdot 256 \cdot 2 = 4{,}096\text{ B/tok/capa}$$
- @ 32K: `2.15 GB` (`2.00 GiB`)
- @ 128K: `8.59 GB` (`8.00 GiB`)
- @ 262K: **`17.18 GB`** (`16.00 GiB`)
- @ 1M: **`68.72 GB`** (`64.00 GiB`)

**Baseline actual operativo (`int8_per_token_head` + `ROT_QK_GAMMA=1.35` en `sk18_attn.py`):**
$$B_{\mathrm{INT8}} = 2 \cdot 4 \cdot 256 \cdot 1\text{ B} + (4 \cdot 2 \cdot 2\text{ B escalas FP16}) = 2{,}064\text{ B/tok/capa}$$
- @ 262K: **`8.66 GB`** (`8.06 GiB`, compresión `1.98×`)

**Generalización para cualquier modelo GQA/MLA:**
$$B_{\mathrm{BF16}} = 2 \cdot H_{\mathrm{kv}} \cdot d_h \cdot 2\text{ B} \quad (\text{GQA}), \qquad B_{\mathrm{MLA,BF16}} = (c_{kv} + d_r) \cdot 2\text{ B} \quad (\text{MLA puro})$$

---

## 2. Los 7 Sistemas Solitónicos de Optimización de KV Cache

### Sistema #1 — PESQ (*Phase-Envelope Split Quantization*) + Balanceo Isométrico $\gamma$ (`WUSH`) + Espejo Reciente `VENT=2`

- **Principio físico:** Separación canónica de Fase y Envolvente con transformación ortogonal bloque-diagonal.
- **Problema del baseline actual:** Una rotación Walsh-Hadamard monolítica $H_{256}$ sobre todo el vector $k \in \mathbb{R}^{256}$ mezcla los 64 canales MRoPE con los 192 canales NoPE, propagando el error de cuantización de baja precisión hacia el sector angular.
- **Formulación matemática:**
  1. **Rotación bloque-diagonal desacoplada:**
     $$R_{\mathrm{KV}} = H_{64} \oplus \big(I_3 \otimes H_{64}\big) \in O(256)$$
     Preserva la ortogonalidad exacta ($R_{\mathrm{KV}}^\top R_{\mathrm{KV}} = I_{256}$) sin mezclar el subespacio de fase (`[0:64]`) con los tres bloques de envolvente (`[64:256]`).
  2. **Balanceo isométrico exacto $\gamma$ (`WUSH`):** para rutas que aún usan escala compartida o para equilibrar el rango dinámico entre sectores antes de cuantizar:
     $$k_r' = \gamma \, k_r, \qquad q_r' = \gamma^{-1} q_r, \qquad \gamma = \sqrt{\frac{\mathbb{E}[\|k_{\mathrm{NoPE}}\|_2]}{\mathbb{E}[\|k_{\mathrm{RoPE}}\|_2]}}$$
     Invariancia exacta: $\langle q_r' \mid k_r' \rangle = \langle \gamma^{-1} q_r \mid \gamma k_r \rangle = \langle q_r \mid k_r \rangle$ ($\Delta = 0$ en FP32). En `wt/qwen3.8-27b-fiber`, $\gamma = 1.35$ (`VLLM_IS_ROT_QK_GAMMA=1.35`) ya está validado.
  3. **Cuantización asimétrica de precisión mixta por sector:**
     - `K_rope[64]` rotado por $H_{64}$ → **INT8** (o FP8) con escala FP16 por `(token, head)`
     - `K_nope[192]` rotado por $I_3 \otimes H_{64}$ → **INT4** simétrico/afín con 1 escala FP16 por bloque de 64 (o por cabeza)
     - `V[256]` rotado por $I_4 \otimes H_{64}$ → **INT4** con escalas FP16 por bloque de 64
     - **Espejo INT8 `VENT=2`:** las últimas 2 páginas activas (`2 × BS`, p.ej. 128–256 tokens más recientes) se espejan en un ring-buffer INT8 (~`50 MiB` totales en 16 capas) para eliminar el error de cuantización de $V$ en el horizonte de corto alcance (en `sk18_attn.py` ya redujo el error relativo de $V$ INT4 de `6.5% → 4.0%` en `L35` y de `5.6% → 0.9%` en `L3`).
- **Presupuesto exacto (`Qwen3.8-27B`):**
  - `K_rope` INT8: $4 \times 64 \times 1\text{ B} = 256\text{ B}$
  - `K_nope` INT4: $4 \times 192 \times 0.5\text{ B} = 384\text{ B}$
  - `V` INT4: $4 \times 256 \times 0.5\text{ B} = 512\text{ B}$
  - Escalas FP16 (`K_rope`: 4, `K_nope`: 4, `V`: 4 → 12 × 2 B = `24 B`, o con escalas g64: `4 + 12 + 16 = 32` × 2 B = `64 B`)
  - **Total:** `1,176 B/tok/capa` (1 escala/sector) a `1,216 B/tok/capa` (`g64`) → **@ 262K = `4.93–5.10 GB` (+`0.05 GB` espejo `VENT=2` ≈ `4.98–5.15 GB`, `3.4×–3.5×` vs BF16)**.
- **Integración con el stack existente:** extensión directa del layout de página de `vllm/idiotsavant/sk18_attn.py` (`sk18h_escribir2` y `sk30_decode`). **Zero-shot (0 entrenamiento).**

---

### Sistema #2 — TransMLA con Escudo de Fase (`PESQ-TransMLA`) + Cuantización Latente INT4

- **Principio físico:** Compresión espectral conjunta de la envolvente $[K_{\mathrm{nope}}; V]$ en un subespacio latente $c_j \in \mathbb{R}^{c_{kv}}$ manteniendo `K_rope` completamente intacto ($\Delta = 0$).
- **Formulación matemática (implementada en `soliton_transmute/operators/trans_mla.py`):**
  Dada la covarianza de calibración de activaciones $\Sigma_x = \mathbb{E}[x x^\top] + \lambda I = L_x L_x^\top$, se factoriza el bloque apilado:
  $$M = \begin{bmatrix} W_{k,\mathrm{nope}} \\ W_v \end{bmatrix} L_x \approx U_{c_{kv}} \Sigma_{c_{kv}} V_{c_{kv}}^\top$$
  definiendo:
  $$W_{dkv} = \Sigma_{c_{kv}}^{1/2} V_{c_{kv}}^\top L_x^{-1} \in \mathbb{R}^{c_{kv} \times D}, \qquad \begin{bmatrix} W_{uk} \\ W_{uv} \end{bmatrix} = U_{c_{kv}} \Sigma_{c_{kv}}^{1/2}$$
  En inferencia, por cada token $j$ **solo se almacena en KV cache**:
  $$\text{KV}_j = \big(\, c_j = W_{dkv} x_j \in \mathbb{R}^{c_{kv}},\;\; k_{j,\mathrm{rope}} = \mathrm{RoPE}(W_{kr} x_j) \in \mathbb{R}^{H_{\mathrm{kv}} d_r} \,\big)$$
- **Absorción exacta en decode (Matrix Absorption, sin materializar $K_{\mathrm{nope}}$ ni $V$):**
  Para cada cabeza de query $h$ asociada a la cabeza KV $g(h)$:
  1. Proyección de query absorbida: $\tilde{q}_{t,h} = W_{uk, g(h)}^\top q_{t,h}^{\mathrm{NoPE}} \in \mathbb{R}^{c_{kv}}$ (una sola GEMV sobre $q$, costo $O(1)$ en longitud de contexto $T$).
  2. Logit exacto sin reconstruir $k_{j,\mathrm{nope}}$:
     $$\langle q_{t,h}^{\mathrm{NoPE}} \mid W_{uk, g(h)} c_j \rangle = \langle \tilde{q}_{t,h} \mid c_j \rangle$$
  3. Salida absorbida:
     $$o_{t,h} = W_{uv, g(h)} \left(\sum_{j=1}^t p_{t,h,j}\, c_j\right)$$
     Se acumula primero el vector latente ponderado $u_{t,h} = \sum_j p_{t,h,j} c_j \in \mathbb{R}^{c_{kv}}$ y se aplica $W_{uv, g(h)}$ **una sola vez al final**.
- **Cuantización PESQ sobre la KV latente:**
  - Aplicar Hadamard $H_{64}$ por bloques a $c_j$ (plegable offline en las filas de $W_{dkv}$ y columnas de $W_{uk}, W_{uv}$ → **costo runtime = 0!**) y cuantizar $c_j$ en **INT4** (`group_size=64`).
  - Mantener $k_{j,\mathrm{rope}}$ en **INT8** (o FP8/FP16).
- **Presupuesto exacto (`Qwen3.8-27B`, $c_{kv} = 768$ con `99.40%` energía medida en nuestro export):**
  - $c_j$ INT4 (`768 × 0.5 B` = `384 B`) + `12` escalas FP16 `g64` (`24 B`) = `408 B`
  - $k_{j,\mathrm{rope}}$ INT8 (`4 × 64 × 1 B` = `256 B`) + `4` escalas FP16 (`8 B`) = `264 B`
  - **Total (`g64`):** `672 B/tok/capa` (`648 B/tok/capa` con 1 escala por tensor) → **@ 262K = `2.72–2.82 GB` (`6.1×–6.3×` vs BF16)**.
  - Con $c_{kv} = 512$ (calibrado en capas medias Zona II): `544 B/tok/capa` → **@ 262K = `2.28 GB` (`7.5×` vs BF16)**.
- **Consecuencia de sistema (Single-GPU 24 GB Breakthrough):**
  - `qwen3.8_27b_soliton_v3_1gpu` (`12.80 GB` pesos + `0.144 GB` estado GDN FP32 = `12.95 GB`) + `2.72 GB` (KV cache **262K tokens completos** con TransMLA `c_kv=768` + PESQ-INT4) = **`15.67 GB` totales en UNA SOLA RTX 3090 (24 GB)**, dejando `>8 GB` de margen para activaciones y batching!
- **Nota de ingeniería:** En `vllm/model_executor/models/soliton_core.py`, la versión actual (`VllmTransMLAAttention`) reconstruye $K_{\mathrm{nope}}$ y $V$ antes de `Attention()` para compatibilidad inmediata con Flash/Triton Attention. Implementar el **camino absorbido nativo** desbloquea inmediatamente el ahorro real de `6.3×` en VRAM y ancho de banda HBM.

---

### Sistema #3 — Condensación Solitón + Radiación (`KV-to-Darboux Condensation`) ★

- **Principio físico:** Descomposición de scattering inverso de toda la historia temporal en tres sectores físicos:
  $$\mathrm{KV}(t) = \underbrace{\mathcal{W}_{\mathrm{local}}(t)}_{\text{ventana deslizante exacta}} \;\oplus\; \underbrace{\mathcal{B}_{\mathrm{sol}}(t)}_{\text{banco discreto de solitones}} \;\oplus\; \underbrace{\big(M_{\mathrm{rad}}(t),\, z_{\mathrm{rad}}(t)\big)}_{\text{radiación condensada } O(1)}$$
- **Diferencia fundamental respecto a H2O / SnapKV / StreamingLLM:**
  Los métodos clásicos de evicción imponen un corte binario: un token evictado se anula a cero, destruyendo su masa en $Z_t$ y provocando deriva de distribución ("topic forgetting") a cientos de miles de tokens. La condensación solitónica **conserva la radiación evictada en un operador recurrente finito** de dimensión constante $O(1)$.
- **Formulación matemática:**
  Sea un presupuesto acotado por cabeza/capa de $W$ tokens locales recientes (p.ej. $W = 1024$) más $B$ ranuras de solitones exactos (p.ej. $B = 2048$). Cuando un token $j$ sale de $\mathcal{W}_{\mathrm{local}}$:
  1. Se evalúa su **energía de modo ligado** $\mathcal{E}_j$ (combinando masa de atención recibida, innovación ortogonal respecto a $\mathcal{B}_{\mathrm{sol}}$, y en híbridos la señal del Sistema #4):
     $$\mathcal{E}_j = \alpha_1 \bar{p}_j + \alpha_2 \big\|(I - P_{\mathcal{B}}) \hat{k}_j^{\mathrm{NoPE}}\big\|_2 + \alpha_3 r_j^{\mathrm{GDN}}$$
  2. **Si $\mathcal{E}_j \ge \tau_{\mathrm{BBP}}$ (Solitón):** se inserta en $\mathcal{B}_{\mathrm{sol}}$ (si está lleno, desplaza al token $m^* = \arg\min_{m \in \mathcal{B}_{\mathrm{sol}}} (\mathcal{E}_m \cdot \rho^{\Delta t_m})$, cuyo vector saliente pasa al paso 3 en lugar de perderse!).
  3. **Si $\mathcal{E}_j < \tau_{\mathrm{BBP}}$ (Radiación) o al ser desplazado de $\mathcal{B}_{\mathrm{sol}}$:** se absorbe en el acumulador recurrente mediante un mapa de características positivo $\phi: \mathbb{R}^{d_n} \to \mathbb{R}_+^{d_\phi}$ (p.ej. $\phi(x) = \mathrm{elu}(x)+1$, o *Positive Random Features* FAVOR+ $\phi_{\mathrm{PRF}}(x) = \frac{1}{\sqrt{m}} \exp(\Omega x - \frac{1}{2}\|x\|^2)$ para aproximación insesgada de $\exp(\langle q|k\rangle / \sqrt{d})$):
     $$M_{\mathrm{rad}} \leftarrow \eta \, M_{\mathrm{rad}} + w_j \, v_j \, \phi(k_j^{\mathrm{NoPE}})^\top \in \mathbb{R}^{d_h \times d_\phi}$$
     $$z_{\mathrm{rad}} \leftarrow \eta \, z_{\mathrm{rad}} + w_j \, \phi(k_j^{\mathrm{NoPE}}) \in \mathbb{R}^{d_\phi}$$
     con factor de amortiguamiento lento $\eta \in [0.9995, 1.0]$ y opcionalmente una actualización tipo **Darboux/Delta** ($M_{\mathrm{rad}} \leftarrow \eta M_{\mathrm{rad}} + \beta_j (v_j - \hat{v}_j)\phi(k_j)^\top$) para evitar sobre-acumulación de tokens repetidos.
  4. **Lectura unificada en decode:**
     $$o_t = \frac{\displaystyle\sum_{j \in \mathcal{W}_{\mathrm{local}} \cup \mathcal{B}_{\mathrm{sol}}} \exp(s_{t,j})\, v_j \;+\; \lambda_{\mathrm{rad}}(q_t)\, M_{\mathrm{rad}}\,\phi(q_t^{\mathrm{NoPE}})}{\displaystyle\sum_{j \in \mathcal{W}_{\mathrm{local}} \cup \mathcal{B}_{\mathrm{sol}}} \exp(s_{t,j}) \;+\; \lambda_{\mathrm{rad}}(q_t)\, \langle z_{\mathrm{rad}} \mid \phi(q_t^{\mathrm{NoPE}}) \rangle}$$
- **Desafío numérico crítico (explicitado para el revisor):**
  En la suma del numerador y denominador, $\exp(s_{t,j})$ puede tener un máximo $m_t = \max_j s_{t,j} \in [5, 25]$, mientras que $\langle z_{\mathrm{rad}} \mid \phi(q_t) \rangle$ depende del tipo de $\phi$:
  - Si $\phi = \mathrm{elu}+1$, su escala NO coincide con $\exp(\langle q|k\rangle/\sqrt{d_h})$, por lo que $\lambda_{\mathrm{rad}}$ requiere calibración cuidadosa (o usar *log-sum-exp* separado + mezcla convexa).
  - Si $\phi = \phi_{\mathrm{PRF}}$ (Performer / FAVOR+ con $d_\phi = 256$ o $512$, incluyendo la norma $\|q\|^2$ y $\|k\|^2$ en el escalado $\exp(( \|q\|^2 + \|k\|^2 ) / (2\sqrt{d}))$ desplazado por $m_t$), entonces $\mathbb{E}[\langle \phi_{\mathrm{PRF}}(q_t) \mid \phi_{\mathrm{PRF}}(k_j)\rangle] = \exp(\langle q_t^{\mathrm{NoPE}} \mid k_j^{\mathrm{NoPE}}\rangle / \sqrt{d_h})$ **tiene exactamente las mismas unidades físicas que el softmax**, eliminando el descalce de escala! (A verificar por el revisor la varianza de $\phi_{\mathrm{PRF}}$ cuando $\|q\| \|k\| / \sqrt{d_h}$ es grande y si conviene *Hybrid Softmax + Linear Gate* o *Taylor-2 clamped*).
- **Presupuesto de memoria $O(1)$ (`Qwen3.8-27B`, independiente de si $T = 262\text{K}$ o $1\text{M}$):**
  - Estado $M_{\mathrm{rad}}$ (`16` capas × `4` KV heads × $256 \times 192$ FP16): **`6.29 MB`** (`16.78 MB` si $d_\phi = 256$ en FP32).
  - Vectores exactos `W=1024 + B=2048 = 3072` tokens/capa:
    - En PESQ-INT4 (`1,176 B`): `16 × 3072 × 1,176 B = 57.8 MB` → **Total ≈ `64 MB`** (`0.064 GB`, **`268×`** @ 262K, **`1,070×`** @ 1M).
    - En TransMLA-INT4 (`648 B`): `16 × 3072 × 648 B = 31.8 MB` → **Total ≈ `38 MB`** (`0.038 GB`, **`450×`** @ 262K, **`1,800×`** @ 1M).
    - Con presupuesto amplio (`W=2048 + B=4096 = 6144` tokens/capa en PESQ-INT4): **Total ≈ `122 MB`** (`0.122 GB`, **`140×`** @ 262K).

---

### Sistema #4 — Resonancia Inter-Fibra GDN → FA (`Cross-Fiber Resonance Score`) ★

- **Principio físico:** Acoplamiento diagnóstico entre las 3 capas dispersivas GDN ($\ell - 3, \ell - 2, \ell - 1$) y la estación no lineal Full Attention $\ell$.
- **El problema que resuelve:** SnapKV y PyramidKV requieren conocer los queries finales del prompt para puntuar qué tokens pasados son importantes — lo que **rompe el prefix caching** (prompt de sistema, repositorios de código compartidos, conversaciones multi-turno).
- **Señal física disponible gratis en streaming ($O(1)$ por token, sin ver el query futuro):**
  En cada capa GDN $l \in \{\ell-3, \ell-2, \ell-1\}$, la recurrencia de Darboux-Manakov:
  $$S_j^{(l)} = \alpha_j^{(l)} S_{j-1}^{(l)} + \beta_j^{(l)} \underbrace{\big(v_j^{(l)} - \alpha_j^{(l)} S_{j-1}^{(l)} \tilde{k}_j^{(l)}\big)}_{\delta_j^{(l)} \;\text{(residuo de innovación)}} (\tilde{k}_j^{(l)})^\top$$
  ya computa en sus registros dos cantidades que miden exactamente cuándo un token amenaza la capacidad de rango 128 de GDN:
  1. **Norma del residuo de innovación:** $\Delta_j^{(l)} = \frac{\|\delta_j^{(l)}\|_2}{\|v_j^{(l)}\|_2 + \epsilon}$ (mide sorpresa ortogonal: si $\Delta_j \approx 0$, el estado GDN ya predijo $v_j$ a partir de $\tilde{k}_j$).
  2. **Energía de escritura y presión de borrado:** $w_j^{(l)} = \beta_j^{(l)}$ y $D_j^{(l)} = -\log \alpha_j^{(l)}$ (un pico en $D_j^{(l)}$ indica que GDN está atenuando el estado previo para abrir espacio por saturación espectral, lo cual pone en peligro los modos ligados antiguos).
- **Score de Resonancia Inter-Fibra por token $j$ para la estación FA $\ell$:**
  $$r_j^{(\ell)} = \frac{1}{3} \sum_{l=\ell-3}^{\ell-1} \left[\, \gamma_\delta \, \overline{\Delta_j^{(l)}} + \gamma_\beta \, \overline{\beta_j^{(l)}} \cdot \overline{\Delta_j^{(l)}} + \gamma_D \, \max\!\big(0,\, \overline{D_j^{(l)}} - \mu_D^{(l)}\big) \,\right]$$
  (promediado sobre las $H_V = 48$ cabezas V en un único escalar FP16 por token — costo de memoria: `2 B/tok`, costo de cómputo: una reducción warp gratis al final de `gdn_arbol` / `chunk_delta_h`!).
- **Regla operativa:**
  - Los tokens con alto $r_j^{(\ell)}$ se marcan **en prefill streaming** como solitones prioritarios para $\mathcal{B}_{\mathrm{sol}}$ en la estación $\ell$, habilitando compresión/evicción **independiente del query** y **100% compatible con prefix caching**.

---

### Sistema #5 — Fusión Elástica de Solitones Pre-RoPE en $\mathbb{C}^{d_r/2}$ (`Complex-Phase Elastic Merging`)

- **Principio físico:** Superposición coherente de paquetes de onda en el marco co-móvil (pre-RoPE) en lugar de promediado destructivo en el marco de laboratorio (post-RoPE).
- **Por qué falla el merging ingenuo de claves:**
  Si dos tokens en posiciones $t_a, t_b$ tienen claves pre-rotación idénticas $k_a^{(0)} = k_b^{(0)} = k_0$, promediar sus claves **después de RoPE** produce en cada frecuencia $\omega_m$:
  $$\frac{1}{2}\big(e^{i\omega_m t_a} + e^{i\omega_m t_b}\big) \hat{k}_{0,m} = \cos\!\left(\frac{\omega_m(t_b - t_a)}{2}\right) e^{i\omega_m \frac{t_a+t_b}{2}} \hat{k}_{0,m}$$
  Cuando $\omega_m(t_b - t_a) \approx \pi$, el factor coseno anula la amplitud (**interferencia destructiva**), corrompiendo el score de atención para todas las frecuencias altas/medias!
- **Formulación elástica exacta:**
  1. **Criterio de colinealidad en envolvente (y cercanía temporal opcional):** dos tokens $a, b$ en $\mathcal{B}_{\mathrm{sol}}$ o al salir de $\mathcal{W}_{\mathrm{local}}$ son candidatos a fusión si:
     $$\langle \hat{k}_a^{\mathrm{NoPE}} \mid \hat{k}_b^{\mathrm{NoPE}} \rangle > \tau_{\mathrm{merge}} \quad (\text{p.ej. } 0.92\text{–}0.96)$$
  2. **Fusión en marco co-móvil (PRE-RoPE) con conservación de masa:**
     Con pesos acumulados $w_a, w_b$ (inicialmente $1$):
     $$w_{ab} = w_a + w_b, \qquad t_{ab} = \frac{w_a t_a + w_b t_b}{w_{ab}}, \qquad \sigma_{t,ab}^2 = \frac{w_a (t_a - t_{ab})^2 + w_b (t_b - t_{ab})^2 + w_a \sigma_{t,a}^2 + w_b \sigma_{t,b}^2}{w_{ab}}$$
     $$k_{ab}^{\mathrm{NoPE}} = \frac{w_a k_a^{\mathrm{NoPE}} + w_b k_b^{\mathrm{NoPE}}}{w_{ab}}, \qquad v_{ab} = \frac{w_a v_a + w_b v_b}{w_{ab}}, \qquad \hat{k}_{ab,m}^{\mathrm{pre}} = \frac{w_a \hat{k}_{a,m}^{\mathrm{pre}} + w_b \hat{k}_{b,m}^{\mathrm{pre}}}{w_{ab}}$$
  3. **Modulación de paquete de onda en la lectura (con sesgo de multiplicidad exacto):**
     Si se rota $\hat{k}_{ab}^{\mathrm{pre}}$ a $t_{ab}$ y se aplica el factor de envolvente gaussiana de la dispersión temporal $\sigma_t$:
     $$\hat{k}_{ab,m}^{\mathrm{eff}} = \exp\!\left(-\tfrac{1}{2}\sigma_{t,ab}^2 \omega_m^2\right) e^{i\omega_m t_{ab}} \hat{k}_{ab,m}^{\mathrm{pre}}$$
     y se evalúa el logit con el **sesgo de multiplicidad exacto**:
     $$s_{t, ab} = \frac{\langle q_t \mid k_{ab}^{\mathrm{eff}} \rangle}{\sqrt{d_h}} + \log(w_{ab})$$
  4. **Propiedades matemáticas exactas:**
     - Si $k_a = k_b$ y $t_a = t_b$ ($\sigma_t = 0$): $\exp(s_{t,ab}) = w_{ab}\exp(s_{t,a}) = \exp(s_{t,a}) + \exp(s_{t,b})$ (**identidad exacta $\Delta = 0$**!).
     - Si $t_a \neq t_b$: las frecuencias bajas ($\omega_m \sigma_t \ll 1$, orden macroscópico del documento) se preservan intactas, mientras que las frecuencias altas ($\omega_m \sigma_t \gg 1$, posición exacta de token) se amortiguan suavemente sin inversión de signo espuria (el factor gaussiano es estrictamente positivo, a diferencia del $\cos(\cdot)$ oscilante).
- **Costo extra por slot fusionado:** solo 1 escalar FP16 `log_w` (el amortiguamiento gaussiano puede pre-aplicarse sobre `K_rope` al momento de fusionar, de modo que **el kernel de decode solo suma `+ log_w[j]` al logit!**).

---

### Sistema #6 — Pirámide de Coherencia por Estación (`Zona I SWA / Zona II Global / Zona III Protegida`) + Cross-Station KV Sharing (`CLA/YOCO`)

- **Principio físico:** Las distintas estaciones Full Attention operan a longitudes de coherencia diferentes a lo largo de la fibra de 64 capas.
- **Asignación por zonas en `Qwen3.8-27B` (16 estaciones FA):**
  - **Zona I — Estaciones tempranas (`L3, L7, L11`, 3 capas):** capturan dependencias locales/sintácticas de corto alcance. Aplicar **Sliding Window Attention (`W = 4096`)** recorta `3/16 = 18.75%` del KV cache global a costo constante (`~19 MB` en PESQ-INT4 o `~10 MB` en TransMLA-INT4) con degradación mínima. *(Nota: `soliton_transmute` ya etiqueta Zona I con `swa_window=2048/4096`).*
  - **Zona II — Estaciones medias (`L15, L19, ..., L51`, 10 capas):** verdaderos repetidores de larga distancia. Aquí se aplica la máxima compresión de envolvente (`TransMLA c_kv=512..768` + `PESQ-INT4` + Sistemas `#3/#4/#5`).
  - **Zona III — Estaciones finales (`L55, L59, L63`, 3 capas, con `L63` protegida como Zona 1):** síntesis de salida y alineación de logits. Mayor precisión (`PESQ K_rope=INT8 + K_nope/V=INT8` o `c_kv=768` en INT8) y mayor presupuesto de $\mathcal{B}_{\mathrm{sol}}$.
- **Extensión con calibración corta (Pass-2 distillation): Cross-Station KV Sharing (`CLA/YOCO` solitónico):**
  - Compartir el subespacio latente $c_j$ entre pares de estaciones consecutivas en Zona II (`L15↔L19`, `L23↔L27`, `L31↔L35`, `L39↔L43`, `L47↔L51`, guardando solo $c_j$ en la estación par y un proyector `W_uk/W_uv` dedicado en la estación impar — o un residuo de rango bajo $\Delta c_j \in \mathbb{R}^{128}$).
  - Reduce las 16 cachés globales a **8–11 cachés efectivas** (`1.5×–2.0×` adicional sobre TransMLA+PESQ). **Requiere Pass-2 heal**, no es zero-shot.

---

### Sistema #7 — Compresión 2D de Página por SVD + Retícula E8P / Lloyd-3bit sobre `V`

- **Principio físico:** Análogo temporal-espacial de `W2_E8_SVD32` (ya validado en GPU RTX 3090 con `cos = 1.000000` en `test_soliton_v3_vllm_gpu.py`).
- **Formulación matemática:**
  Una página completa de `P = 64` tokens consecutivos en una cabeza KV conforma una matriz de valores $V_{\mathrm{page}} \in \mathbb{R}^{64 \times 256}$ (16,384 elementos = `32 KB` en BF16). En texto/código natural, los tokens vecinos comparten contexto temático y la matriz $V_{\mathrm{page}}$ tiene fuerte concentración espectral:
  $$V_{\mathrm{page}} \approx \underbrace{U_r \Sigma_r W_r^\top}_{\text{Top-}r \text{ modos ligados de página (FP16/INT8)}} \;+\; \underbrace{\mathcal{Q}_{\mathrm{E8/2b}}\!\big((V_{\mathrm{page}} - U_r \Sigma_r W_r^\top) H_{64}\big)}_{\text{residuo isotrópico opcional en 2 bits}}$$
  - Solo rama de bajo rango ($r = 16$, INT8): $U_r \Sigma_r \in \mathbb{R}^{64 \times 16}$ (`1,024 B`) + $W_r \in \mathbb{R}^{16 \times 256}$ (`4,096 B`) + escalas (`~160 B`) = **`5.28 KB` vs `32 KB` BF16 (`6.1×`)**, o **`~1.5×` menor que `V` INT4** (`8.2 KB`), con la ventaja adicional de poder **absorber $W_r$ después de multiplicar $p_{\mathrm{page}}^\top (U_r \Sigma_r)$** (computando `p @ U_r` de tamaño `16` en registros sin materializar los 64×256 elementos de $V$!).
  - Con residuo E8P 2-bit opcional (`4.1 KB`): **`9.4 KB`**, calidad casi lossless a `2.35 bpw` efectivos.
- **Punto crítico abierto para el revisor:** calcular el costo de SVD al cerrar cada página de 64 tokens (¿SVD exacta en GPU vs. 2–3 iteraciones de *Randomized Range Finder / Subspace Iteration* en Triton/CUDA?) y si realmente conviene frente a **Sistema #2 (`TransMLA` con $W_{dkv}$ precomputado a costo 0 por página)**.

---

## 3. Tabla Cuantitativa Comparativa y Matriz de Composabilidad (`Qwen3.8-27B`)

### 3.1 Presupuesto de VRAM de KV Cache (`16` capas FA, `4` KV heads, $d_h = 256$)

| Combinación de Sistemas | B/tok/capa | @ 32K | @ 128K | @ 262K | @ 1M | Compresión (@262K) | ¿Zero-shot? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Baseline BF16 | `4,096 B` | `2.15 GB` | `8.59 GB` | `17.18 GB` | `68.72 GB` | `1.0×` | Sí |
| `int8_per_token_head` (`sk18_attn` actual) | `2,064 B` | `1.08 GB` | `4.33 GB` | `8.66 GB` | `34.63 GB` | `2.0×` | Sí |
| **#1 PESQ** (`K_rope` INT8 + `K_nope/V` INT4 + `VENT=2`) | `1,176 B` | `0.67 GB` | `2.52 GB` | **`4.98 GB`** | `19.78 GB` | **`3.5×`** | **Sí** |
| **#2 TransMLA (`c_kv=768`) + PESQ-INT4** (`g64`) | `672 B` | `0.35 GB` | `1.41 GB` | **`2.82 GB`** | `11.27 GB` | **`6.1×`** | **Sí (SVD)** |
| **#2 (`c_kv=768`) + #6 Zona I SWA (`L3,L7,L11`, `W=4096`)** | `546 B` ef. | `0.30 GB` | `1.16 GB` | **`2.30 GB`** | `9.17 GB` | **`7.5×`** | **Sí** |
| **#2 (`c_kv=512` Zona II) + #6 Zona I SWA + #6 CLA (Pass-2)** | `~360 B` ef. | `0.19 GB` | `0.76 GB` | **`1.51 GB`** | `6.04 GB` | **`11.4×`** | Pass-2 |
| **#1 + #3/#4 Condensación Darboux (`W=1024 + B=2048 + M_rad`)** | **$O(1)$** | `0.06 GB` | `0.06 GB` | **`0.06 GB`** | **`0.06 GB`** | **`268×`** (`1070×` @1M) | **Sí** |
| **#2 + #3/#4/#5 (`W=2048 + B=4096 + M_rad` TransMLA-INT4)** | **$O(1)$** | `0.07 GB` | `0.07 GB` | **`0.07 GB`** | **`0.07 GB`** | **`245×`** (`980×` @1M) | **Sí** |

### 3.2 Matriz de Composabilidad

| Par de Sistemas | ¿Se componen / multiplican? | Observación técnica |
|---|---|---|
| `#1 PESQ` + `#2 TransMLA` | **Sí (sinergia directa)** | `#2` colapsa `[K_nope; V]` en `c_kv`; `#1` cuantiza `c_kv` en INT4 rotado y protege `K_rope` en INT8. |
| `#1/#2` + `#3 Condensación` | **Sí (ortogonales)** | `#1/#2` reducen bytes por slot en $\mathcal{W}_{\mathrm{local}} \cup \mathcal{B}_{\mathrm{sol}}$; `#3` acota el número de slots a $O(1)$ y absorbe el resto en $M_{\mathrm{rad}}$. |
| `#3 Condensación` + `#4 Resonancia GDN` | **Sí (acoplados)** | `#4` provee el score streaming sin query futuro que decide qué tokens entran en $\mathcal{B}_{\mathrm{sol}}$ vs. $M_{\mathrm{rad}}$. |
| `#3/#4` + `#5 Fusión Elástica` | **Sí (complementarios)** | Antes de degradar un solitón desplazado a radiación $M_{\mathrm{rad}}$, `#5` intenta fusionarlo elásticamente con un solitón colineal existente en $\mathcal{B}_{\mathrm{sol}}$. |
| `#1/#2` + `#6 Zona I SWA` | **Sí (aditivo directo)** | SWA recorta el horizonte de `L3, L7, L11` sin cambiar el kernel de las capas globales. |
| `#2 TransMLA` vs `#7 Page-SVD` | **Solapamiento parcial** | Ambos explotan bajo rango de `V`. `#2` es estático (costo 0 en runtime, sirve también para `K_nope`); `#7` es adaptativo por página de 64 tokens pero exige factorización online al cerrar cada página. |

---

## 4. Puntos Críticos Abiertos para Auditoría del Revisor (`Gemini Carbon High`)

Se solicita al revisor auditar con rigor matemático y de sistemas las siguientes preguntas críticas y proponer el código y tests de referencia para los 7 sistemas:

1. **Calibración de escala en Sistema #3 (`M_rad` vs. Softmax):** ¿Qué feature map $\phi(\cdot)$ y qué normalización (FAVOR+ PRF con shift por $m_t$, Taylor-2 con clipping, o *Gated Dual-Branch Softmax + Linear*) garantiza estabilidad numérica FP16/BF16 sin explosión ni colapso del denominador $Z_t$ a $T = 262\text{K}$–$1\text{M}$?
2. **Integración exacta de Sistema #1 y #2 en `sk18_attn.py` y `soliton_core.py`:** ¿Cuál es el layout de memoria óptimo por página (`BS=16` o `BS=64`, alineación a 128 bytes para transacciones `LDG.128` en `sm_86` y `simdgroup_matrix` en Apple Metal) para almacenar `(K_rope INT8, c_kv INT4, escalas, log_w)`?
3. **Verificación del Sistema #4 (`Cross-Fiber Resonance Score`):** ¿Es el residuo $\delta_j = v_j - \alpha_j S_{j-1}\tilde{k}_j$ invariante o sensible a la escala de $v_j$ entre cabezas GDN, y qué normalización exacta evita que una sola cabeza ruidosa domine el score?
4. **Estabilidad del Sistema #5 (Fusión Elástica Pre-RoPE):** ¿En qué régimen de distancia temporal $\Delta t$ el factor de amortiguamiento gaussiano $\exp(-\frac{1}{2}\sigma_t^2 \omega_m^2)$ es superior a guardar el centroide sin amortiguamiento, y cómo evitar sesgo en consultas posicionales estrictas (código, citas exactas)?
5. **Viabilidad real del Sistema #7 (Page-SVD) frente a Sistema #2 (TransMLA):** ¿Justifica el costo de factorización online (p.ej. 2 pasos de *subspace iteration* en Triton) frente a TransMLA estático, o solo conviene en modelos **no-TransMLA** (GQA puro sin transmutación)?
6. **Falsación experimental:** definir los tests unitarios de invariancia exacta ($\Delta = 0$), los microbenchmarks de ancho de banda HBM y la batería de falsación (`NIAH` multi-KV `K=32/64/128`, `RULER`, perplejidad a 32K–262K) con criterios cuantitativos estrictos de **PASS/FAIL** para cada sistema.


---

## 5. Resumen de la Auditoría (`Gemini Carbon High`)

> **Documento completo de auditoría, layouts de memoria, código ejecutable y suite de tests:** [`kv_cache_solitonica_revision_y_codigo.md`](./kv_cache_solitonica_revision_y_codigo.md)  
> **Verificación empírica en CPU (`testspane`):** `kv-soliton-7sys-cpu-audit` (`7/7` etapas `OK`, `rc=0` en `6.8 s`, 100% CPU sin tocar GPUs).

### 5.1 Tabla de Veredictos de los 7 Sistemas

| Sistema | Veredicto (`Gemini Carbon High`) | Bytes/tok/capa Corregidos | KV @ 262K (`16` capas) | Compresión vs BF16 | Prioridad |
|---|---|---:|---:|---:|:---:|
| **#1 PESQ + `WUSH` $\gamma$ + Espejo `VENT=2`** | **Aprobado con corrección matemática** | `1,216 B` (`77,824 B/pág`, `BS=64`) | `5.15 GB` (incl. `VENT=2`) | `3.34×` | **P0** |
| **#2 `PESQ-TransMLA` (`c_kv=768`) Absorbido** | **Aprobado con corrección matemática** | `680 B` (INT4) / `712 B` (Spectral-Tiered) | `2.85 GB` / `2.99 GB` | `6.02×` / `5.75×` | **P0** |
| **#3 Condensación Solitón + Radiación (`M_rad`)** | **Experimental / requiere ablación** | **$O(1)$** (`3,072` slots + `12.7 MB` FP32) | `0.049 GB` (#2) / `0.073 GB` (#1) | `350×` / `235×` | **P2** |
| **#4 Resonancia Inter-Fibra GDN → FA** | **Aprobado con corrección matemática** | `+0 B` permanentes (`8 B/tok` efímero) | Sin sobrecosto permanente | Habilita prefix-cache en #3/#5 | **P1** |
| **#5 Fusión Elástica Pre-RoPE en $\mathbb{C}^{d_r/2}$** | **Experimental / requiere ablación** | `+8 B/tok` (`log_w` + meta en página) | Mantiene cota $O(1)$ | `1.6×–2.2×` horizonte ef. | **P2** |
| **#6A Pirámide Zona I SWA (`L3,L7,L11`, `W=4096`) + Zona III** | **Aprobado** | `561 B` ef. @262K (con #2 `680 B`) | `2.35 GB` | `7.31×` | **P0** |
| **#6B Cross-Station KV Sharing (`CLA` Zona II)** | **Aprobado con corrección matemática (Pass-2)** | `~339 B` ef. @262K (con #2 `c_kv=512` + #6A) | `1.43 GB` (`5.68 GB` @ 1M!) | `12.04×` | **P1** |
| **#7 Page-SVD 2D + Retícula E8P sobre `V`** | **Experimental / requiere ablación** | `960 B` (**7A** `r=0`) / `1,042 B` (**7B** `r=4`) | `4.03 GB` / `4.37 GB` | `4.26×` / `3.93×` | **P2 (solo GQA fijo)** |

### 5.2 Siete Correcciones Críticas Clave

1. **Acoplamiento no lineal de `k_norm` en Sistema #2 (`Bug bloqueante resuelto con Δ = 0`):** en `Qwen3.8-27B` (`trans_mla.py:258`, `soliton_core.py:2613`), `ZeroCenteredRMSNorm(256)` normaliza `[k_rope_pre, W_uk c_kv]` por cabeza KV $g \in \{0..3\}$, pero **`V = W_uv c_kv` no pasa por `k_norm`**. Para lograr absorción exacta ($\Delta_{\max} = 4.10 \times 10^{-7}$ medido en FP32), es obligatorio plegar offline `1 + w_knorm[64:256]` en `W_uk` y almacenar `r_knorm` (`4 × FP16 = 8 B/tok/capa`) en la página KV, multiplicando el logit latente por `r_knorm[j, g]` sin escalar la acumulación de valores. Además, cuantizar el primer bloque SVD `c_kv[0:64]` en INT8 (`+32 B/tok`, *Spectral-Tiered PESQ*) y el resto en INT4 recortado (`0.88`) sube el coseno de `0.9916 → 0.9961`, y el prefill debe usar FlashAttention no-absorbido para evitar un sobrecosto de `3.25×` en FLOPs.
2. **Reserva de página `BS = 64` alineada a 128 B y simplification PTX en Sistema #1:** PESQ (`304 B/tok/head`) no cabe en `int4_per_token_head` (`264 B/tok/head`); requiere un modo propio de `77,824 B/página = 608 × 128 B` con `BS = 64` (ya que `BS = 16` deja filas de `8 B < 16 B` en `V_T`, rompiendo `cp.async.cg`). En PTX, $R_{\mathrm{KV}} = I_4 \otimes H_{64}$ elimina las 2 últimas etapas `shfl_xor` (`8, 16`) de `fwht_lanes`, corrige el sesgo de truncado con `(x + 4) >> 3` y reduce `31.6×` la contaminación de fase MRoPE ante outliers NoPE.
3. **Explosión de varianza de FAVOR+ y muerte por ULP FP16 en Sistema #3:** con QK-Norm ($\|q\|_2 \approx 16$), FAVOR+ $\phi_{\mathrm{PRF}}$ presenta varianza relativa $\propto \exp(24)/d_\phi \approx 2.65 \times 10^{10}/d_\phi$, y guardar `M_rad` en FP16 desborda (`Inf`) o pierde actualizaciones por `ULP = 1.0` a `2048`. Se reemplaza por un acumulador **FP32 auto-reescalado** (`12.68 MB` totales) con $\phi$ positivo normalizado en $\mathbb{S}^{255}$ y fusión en espacio `Log-Sum-Exp` por cumulantes de 2º orden compatible con `Mp30/Lp30` de `sk30_union`.
4. **Singularidad $\|v_j\| \to 0$ y extracción WY sin costo en Sistema #4:** el cociente $\|\delta_j\| / (\|v_j\| + \epsilon)$ explota a $>10^4$ en cabezas V silenciosas con estado previo no nulo. Se corrige a la norma triangular simétrica $\widehat{\Delta}_j = \|\delta_j\| / (\|v_j\| + \|\hat{v}_j\| + \epsilon) \in [0, 1]$, evaluando el producto $\tilde{\beta}_j \widehat{\Delta}_j$ por cabeza antes de promediar grupos `48 → 4` y extrayendo $\beta_j \delta_j \equiv u_{\mathrm{chunk}}[j]$ directamente del solver WY por chunks (`soliton_core.py:1697`).
5. **Guarda cuádruple contra corrupción de valores en Sistema #5:** fusionar solo por similitud de clave NoPE destruye variables reasignadas y `NIAH` multi-valor (`k_a ≈ k_b`, `v_a != v_b`). Se exige simultáneamente $\cos(v_a, v_b) \ge 0.95$ (o $\cos(c_a, c_b) \ge 0.96$ en TransMLA), diferencia relativa de norma $\le 0.15$, $|\Delta t| \le 4096$ ($\sigma_t \le 2048$), fase acumulada en FP64 y exclusión estricta de sinks ($t < 64$) y tokens multimodales 3D MRoPE.
6. **Desbloqueo real de SWA y CLA en Sistema #6 (`sk18_attn.py` y `soliton_core.py`):** se identificó que `sk18_attn.py:186` apaga PN131 cuando `sliding_window` está activo y que `VllmTransMLAAttention` (`is_cla_follower=True`) instancia hoy un `Attention()` propio que duplica la KV cache en VRAM (`0 B` ahorrados). Conectar `k_min_swa` en `sk30_decode` y `kv_sharing_target_layer_name` en `VllmTransMLAAttention` desbloquea los `2.35 GB` (`P0`, zero-shot) y `1.43 GB` (`P1`, Pass-2) @ `262K`.
7. **Corrección de tasa de bits en Sistema #7 (`4.78 bpw` → `2.25 / 2.88 bpw`):** en páginas de `64 × 256`, `SVD(r=16, INT8) + E8P_2b` consume `4.78 bpw` (mayor que INT4 `4.25 bpw`) y queda dominado por Sistema #2 en `SolitonCore`. Para modelos GQA externos con pesos fijos, se aprueban únicamente las variantes corregidas **7A (`Hadamard + E8P 2b`, `r=0`, `2.25 bpw`, `0` SVDs online)** y **7B (`SVD r=4 INT8 + E8P 2b`, `2.88 bpw`, `SNR = 29.1 dB`)**.
