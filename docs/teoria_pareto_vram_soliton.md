# Teoría Matemática de la Frontera de Pareto VRAM–Calidad para Arquitecturas Frontera (Soliton KKT)

> **Pregunta guía:** *¿Se puede derivar matemáticamente el punto óptimo (y tamaño mínimo en VRAM) alcanzable dado un modelo de tamaño $X$ y características arquitectónicas $c$, para visualizarlo y explorar perillas de calidad vs. memoria en tiempo real?*
>
> **Respuesta corta:** **Sí.** La frontera óptima $\Delta\mathrm{KL}^*(M_{\mathrm{VRAM}} \mid X, c)$ tiene derivación cerrada mediante **Teoría Rate-Distortion con Water-Filling de Karush–Kuhn–Tucker (KKT)** acoplada al espectro de valores singulares de TransMLA/MLA y acotada por pisos físicos incompresibles (*estados ligados*).
>
> **Cero descarga de pesos:** Calcular toda la curva Pareto VRAM–Calidad de cualquier modelo de HuggingFace requiere **únicamente su archivo `config.json` (o `params.json` en Mistral, ~3 KB)** y los metadatos `safetensors.total` de la API — **cero descarga de shards `.safetensors`**. El simulador interactivo con buscador HuggingFace en 1 click y los 19 modelos frontera de dic-2026 vive en [`simulador_pareto_vram.html`](simulador_pareto_vram.html).

---

## 1. Parametrización Generalizada $(X, c)$: Híbridos GDN/Mamba, MoE, MLA, SWA, Loop y Engram

Sea cualquier modelo moderno (Híbrido GDN/Linear/Mamba + Attention, MLA nativo, MoE disperso, SWA, Loop Transformer o Denso GQA) especificado por su vector arquitectónico $c$ extraído directamente de `config.json` / `params.json`:

$$c = \bigl(L_{\mathrm{GDN}},\; L_{\mathrm{FA}},\; L_{\mathrm{loop}},\; D,\; D_{\mathrm{ff}},\; H_k,\; H_v,\; d_k,\; d_v,\; k_{\mathrm{conv}},\; H_q,\; H_{\mathrm{kv}},\; d_h,\; f_{\mathrm{rope}},\; g_q,\; V,\; \tau_{\mathrm{tie}},\; E,\; k,\; D_{\mathrm{exp}},\; D_{\mathrm{sh}},\; L_{\mathrm{dense}},\; c_{\mathrm{kv}}^{\mathrm{nat}},\; r_{\mathrm{swa}},\; W_{\mathrm{swa}},\; N_{\mathrm{Engram}},\; T_{\mathrm{ctx}},\; B,\; \mathrm{TP}\bigr)$$

donde $L = L_{\mathrm{GDN}} + L_{\mathrm{FA}}$ son las **capas físicas** almacenadas en disco/VRAM, $L_{\mathrm{kv}}^{\mathrm{FA}} = L_{\mathrm{FA}} + L_{\mathrm{loop}}$ son las capas efectivas de atención para el KV cache (en un **Loop Transformer** como `GLM-5.4`, las 28 capas en bucle se almacenan **una sola vez** en VRAM de pesos pero ejecutan 2 pasadas: $26 + 28\times 2 + 24 = 106$ capas efectivas), $E$ es el número de expertos MoE enrutados ($k$ activos por token), $c_{\mathrm{kv}}^{\mathrm{nat}}$ el rango MLA nativo (`kv_lora_rank`), $(r_{\mathrm{swa}}, W_{\mathrm{swa}})$ la fracción y ventana de *Sliding Window Attention*, y $N_{\mathrm{Engram}}$ los parámetros de memoria dispersa *lookup* (e.g., `196B` en `DeepSeek-V4.1-Flash`, descargable a CPU RAM/NVMe).

Definiendo las dimensiones auxiliares:
$$D_{\mathrm{qkv}}^{\mathrm{GDN}} = 2 H_k d_k + H_v d_v, \qquad D_v^{\mathrm{GDN}} = H_v d_v, \qquad R_{\mathrm{rope}} = (H_q + H_{\mathrm{kv}})\, d_{\mathrm{rope}}$$
$$R_{\mathrm{nope}} = g_q H_q d_h + 2 H_{\mathrm{kv}} d_h - R_{\mathrm{rope}}, \qquad D_{\mathrm{kv}}^{\mathrm{nope}} = H_{\mathrm{kv}}(2 d_h - d_{\mathrm{rope}})$$

el total de parámetros del *backbone* $X = N_1 + N_2 + N_3 + N_4$ se descompone exactamente en las **4 Zonas Solitónicas de Sensibilidad**:

| Zona | Componentes | Fórmula exacta de parámetros $N_i(c)$ | Qwen3.8-27B (exacto, $\Delta=0$) |
| :--- | :--- | :--- | ---: |
| **Zona 1** *(Invariantes / Estados ligados)* | RMSNorms, `q_norm`/`k_norm`, `A_log`, `dt_bias`, `conv1d`, `in_proj_a/b`, routers MoE ($L_{\mathrm{moe}} D E$), y subespacio PESQ `w_qk_rope` | $D(1+2L) + L_{\mathrm{GDN}}(2H_v + d_v + k_{\mathrm{conv}}D_{\mathrm{qkv}}^{\mathrm{GDN}} + 2H_v D) + L_{\mathrm{FA}}(2d_h + R_{\mathrm{rope}} D) + L_{\mathrm{moe}} D E$ | `173,039,104` *(0.64%)* |
| **Zona 2** *(Mixers de transporte)* | GDN (`qkv`, `z`, `out`) + FA (`w_qkvg_nope`, `o_proj`; o proyecciones MLA nativas $W_{DQ}, W_{UQ}, W_{DKV}, W_{UKV}, W_O$) | $L_{\mathrm{GDN}} D(D_{\mathrm{qkv}}^{\mathrm{GDN}} + 2D_v^{\mathrm{GDN}}) + L_{\mathrm{FA}}\, N_{2,\mathrm{FA}}^{\mathrm{GQA/MLA}} + \Delta N_{\mathrm{MLA}}(c_{\mathrm{kv}})$ | `7,067,402,240` *(26.28%)* |
| **Zona 3** *(Capacidad FFN / Expertos MoE)* | Capas densas (`gate/up/down`) + **todos los $E$ expertos MoE** y expertos compartidos | $m_{\mathrm{mlp}}\, D\bigl[L_{\mathrm{dense}} D_{\mathrm{ff}} + L_{\mathrm{moe}}(E\, D_{\mathrm{exp}} + D_{\mathrm{sh}})\bigr]$ *(con $m_{\mathrm{mlp}}=3$ SwiGLU, o $2$ en ReLU²)* | `17,112,760,320` *(63.63%)* |
| **Zona 4** *(Vocabulario)* | `embed_tokens` (+ `lm_head` si $\tau_{\mathrm{tie}}=2$) | $\tau_{\mathrm{tie}}\, V\, D$ | `2,542,796,800` *(9.45%)* |
| **Total $X$** | **Backbone texto completo** | $\sum_{i=1}^4 N_i(c)$ *(anclado exactamente a `safetensors.total` en consultas HF Live)* | **`26,895,998,464`** |

> **Palanca masiva de Soliton V3 en modelos MoE:** En un modelo MoE (`Qwen4-35B-A3B`, `GLM-5.4`, `DeepSeek-V4.1-Flash`, `Mistral-Large-3`), solo se activan $k$ expertos por token ($X_{\mathrm{act}} \ll X$), pero **los $E$ expertos completos residen simultáneamente en VRAM dentro de la Zona 3**, representando entre el **`88%` y `97%`** del peso total del modelo. Aplicar `Hadamard + E8P/Lloyd-Max + SVD32` sobre la Zona 3 multiplica el ahorro total de VRAM mucho más que en arquitecturas densas.

---

## 2. Ecuación Exacta de VRAM en Tiempo de Ejecución

Para una configuración $\theta = (b_2, b_3, b_4, r_{\mathrm{svd}}, c_{\mathrm{kv}}, q_{\mathrm{kv}}, q_{\mathrm{gdn}}, \text{PESQ}, \text{Rot}, \text{Offload}, \text{EngramOffload})$, la memoria total ocupada (en GB decimales, $1\,\mathrm{GB} = 10^9\,\mathrm{B}$, coherente con los manifiestos `safetensors`) es:

$$M_{\mathrm{VRAM}}(\theta) = M_{\mathrm{Z1}}^{\mathrm{FP32+}} + M_{\mathrm{Z2}}(b_2, c_{\mathrm{kv}}) + M_{\mathrm{Z3}}(b_3, r_{\mathrm{svd}}) + M_{\mathrm{Z4}}(b_4) + M_{\mathrm{Engram}}^{\mathrm{VRAM}} + M_{\mathrm{GDN\_state}}^{\mathrm{FP32}} + M_{\mathrm{KV}}(T_{\mathrm{ctx}}, B, c_{\mathrm{kv}}, q_{\mathrm{kv}}) + M_{\mathrm{act+graphs}}$$

Desglose exacto de cada término:

1. **Zona 1 (Invariantes protegidos):**
   $$M_{\mathrm{Z1}}^{\mathrm{FP32+}} = 10^{-9}\Bigl[4\, N_{1,\mathrm{fp32}} + 2\, N_{1,\mathrm{ab+router}} + N_{1,\mathrm{rope}}\Bigl(1 + \tfrac{2}{D}\Bigr)\Bigr]$$
   En `Qwen3.8-27B` (`single_gpu_equilibrado`): $10.58\,\mathrm{MB}$ (FP32) $+ 47.19\,\mathrm{MB}$ (`in_proj_a/b` FP16) $+ 146.86\,\mathrm{MB}$ (`w_qk_rope` W8 per-channel) $= \mathbf{0.2046\,\mathrm{GB}}$ exactos.

2. **Bits efectivos con escalas de grupo y residuo SVD de estado ligado:**
   $$b_{\mathrm{eff}}(b, g) = \begin{cases} 16 & b = 16 \text{ (BF16/FP16)} \\ 8 + 16/D_{\mathrm{in}} & b = 8 \text{ (per-channel)} \\ b + 16/g & b \in [2, 8) \text{ (group-wise, } g=64\text{)} \end{cases}, \qquad \Delta b_{\mathrm{SVD}}(r_{\mathrm{svd}}) = \frac{16\, r_{\mathrm{svd}}\, (D + D_{\mathrm{ff}})}{D\, D_{\mathrm{ff}}}$$
   En `Qwen3.8-27B` ($r_{\mathrm{svd}}=32$): $\Delta b_{\mathrm{SVD}} = 0.1294\,\mathrm{bpw}$, llevando `W2_E8_SVD32_G64` a $2.25 + 0.1294 = 2.3794\,\mathrm{bpw}$. Así $M_{\mathrm{Z}i} = \frac{N_i \cdot b_{\mathrm{eff}, i}}{8 \times 10^9}$.

3. **Memoria Engram (opcional, `DeepSeek-V4.1-Flash`):**
   $M_{\mathrm{Engram}}^{\mathrm{VRAM}} = 0$ cuando `EngramOffload = ON` (la tabla *lookup* dispersa de `196B` reside en CPU RAM / NVMe con sobrecosto mínimo de latencia al consultarse por *hash*), o $+N_{\mathrm{Engram}}\cdot \min(8, b_4)/(8\times 10^9)$ si se fuerza en VRAM.

4. **Estado recurrente activo de Gated DeltaNet / SSM ($\mathcal{O}(1)$ en contexto):**
   $$M_{\mathrm{GDN\_state}}(B, q_{\mathrm{gdn}}) = \frac{B \cdot L_{\mathrm{GDN}} \cdot H_v \cdot d_k \cdot d_v \cdot (q_{\mathrm{gdn}}/8)}{10^9}$$
   En `Qwen3.8-27B` con $B=1, q_{\mathrm{gdn}}=32$ (FP32 obligatorio): $48 \times 48 \times 128 \times 128 \times 4\,\mathrm{B} = 150{,}994{,}944\,\mathrm{B} = \mathbf{144.0\,\mathrm{MiB}}$ (`0.1510 GB` decimales; `0.144 GiB` en `eval_27b_v3_1gpu_report.json`), totalmente independiente de $T_{\mathrm{ctx}}$.

5. **KV Cache en capas de Atención (TransMLA/MLA + SWA + Loop + L2 Hadamard RAM Offload `3.88×`):**
   Combinando compresión de páginas frías (`3.88×` más allá de una ventana caliente de `4K` tokens) y *Sliding Window Attention* de fracción $r_{\mathrm{swa}}$ y ventana $W_{\mathrm{swa}}$:
   $$T_{\mathrm{global}}(T_{\mathrm{ctx}}) = \begin{cases} T_{\mathrm{ctx}} & \text{sin offload} \\ \min(T_{\mathrm{ctx}}, 4096) + \dfrac{\max(0, T_{\mathrm{ctx}} - 4096)}{3.88} & \text{con L2 Hadamard RAM Offload} \end{cases}$$
   $$T_{\mathrm{eff}}(T_{\mathrm{ctx}}) = (1 - r_{\mathrm{swa}})\, T_{\mathrm{global}}(T_{\mathrm{ctx}}) + r_{\mathrm{swa}}\, \min(T_{\mathrm{ctx}}, W_{\mathrm{swa}})$$
   $$M_{\mathrm{KV}}(T_{\mathrm{ctx}}, B, c_{\mathrm{kv}}, q_{\mathrm{kv}}) = \frac{B \cdot L_{\mathrm{kv}}^{\mathrm{FA}} \cdot (c_{\mathrm{kv}} + E_{\mathrm{rope}}) \cdot T_{\mathrm{eff}}(T_{\mathrm{ctx}}) \cdot (q_{\mathrm{kv}}/8)}{10^9}$$
   donde $E_{\mathrm{rope}} = d_{\mathrm{rope}}$ en MLA nativo (`512 + 64 = 576` elementos/token/capa en `DeepSeek-V4`, `GLM-5.4`, `Mistral-Large-3`, `Kimi-K3.1`) y $E_{\mathrm{rope}} = H_{\mathrm{kv}} d_{\mathrm{rope}}$ en GQA/TransMLA (`768 + 4\cdot 64 = 1024` en `Qwen3.8-27B` $\implies$ compresión exacta **$2.00\times$** respecto a `2048`).

6. **Activaciones, CUDA Graphs y Overhead por GPU ($M_{\mathrm{act+graphs}}$):**
   $$M_{\mathrm{act+graphs}}(\mathrm{TP}, B, D) = \mathrm{TP}\cdot\Bigl(0.35 + 0.80\,\min\bigl(1.6, \tfrac{D}{5120}\bigr)\Bigr) + 0.12\,\frac{D}{5120}\sqrt{B}\quad [\mathrm{GB}]$$
   En inferencia con paralelismo tensorial $\mathrm{TP}$, la memoria por GPU es $M_{\mathrm{GPU}} = \frac{M_{\mathrm{weights}} + M_{\mathrm{GDN\_state}} + M_{\mathrm{KV}}}{\mathrm{TP}} + M_{\mathrm{ov,1GPU}} + \frac{M_{\mathrm{act}}}{\sqrt{\mathrm{TP}}}$.

---

## 3. Teoría Rate-Distortion y Water-Filling Solitónico (Óptimo KKT)

### 3.1 Expansión de Fisher y Conformación Solitónica

Por expansión de segundo orden de la divergencia de Kullback–Leibler alrededor de los pesos de referencia $\theta_0$ con matriz de información de Fisher $F = \nabla_\theta^2 \mathrm{KL}(p_{\theta_0}\|p_\theta)\big|_{\theta_0}$ y teorema de alta tasa de Bennett / Panter–Dite:

$$\Delta\mathrm{KL}(\theta) \approx \sum_{i \in \{2,3,4\}} \underbrace{\left(\frac{26.9\times 10^9}{X}\right)^{\gamma_X} \frac{N_i}{N_{\mathrm{tot}}}\; K_i\; \eta_{\mathrm{moe}, i}\; c_{\mathrm{rot}, i}\; 2^{-2 b_i}}_{\Delta\mathrm{KL}_i(b_i)} + \Delta\mathrm{KL}_{\mathrm{MLA}}(c_{\mathrm{kv}}) + \Delta\mathrm{KL}_{\mathrm{pisos}}$$

con $\gamma_X = 0.15$ y sensibilidades físicas calibradas $S_i \equiv \bigl(\frac{26.9\times 10^9}{X}\bigr)^{0.15}\frac{K_i \eta_{\mathrm{moe}, i}}{N_{\mathrm{tot}}}$:
- **Zona 3 (MLPs / Expertos MoE, $K_3 = 10.2$):** menor sensibilidad por parámetro por alta redundancia espectral y bajo *Block Influence* (medido en `perfil_27b_espectral.json`: $\overline{\mathrm{BI}} = 0.0462$, capas interiores hasta `0.006`). En MoE, $\eta_{\mathrm{moe},3} = 0.72 + 0.28\,(N_{3,\mathrm{act}}/N_3)$ refleja la menor frecuencia media de activación por experto enrutado. Dentro de Zona 3, las capas frontera (`L00/L01/L62/L63`, con `BI(L00) = 0.913`) requieren $+1.0\text{--}1.5$ bits sobre las capas profundas interiores (`W4` vs `W3-Lloyd` vs `W2-E8+SVD32`).
- **Zona 2 (Mixers GDN / FA / MLA, $K_2 = 60.0$, ratio $K_2/K_3 \approx 5.9\times$):** sensibilidad amplificada por el **tiempo de residencia de Lyapunov** $\omega_l = \frac{1}{1-\bar{\alpha}_l}$ en capas GDN y el transporte de atención entre tokens.
- **Zona 4 (`embed_tokens` + `lm_head`, $K_4 = 1280.0$, ratio $K_4/K_2 \approx 21.3\times$):** `lm_head` proyecta directamente a los logits del `softmax` sin amortiguación residual.
- **Ganancia de rotación/shaping $c_{\mathrm{rot}, i}$ (`Hadamard + E8P/Lloyd-Max + SVD32 + RA-GPTQ`):**
  La rotación ortogonal de Walsh–Hadamard gaussianiza las colas pesadas ($\kappa \to 3$), Lloyd-Max 3b alcanza **`15.046 dB`** de SNR medio, E8P+SVD32 alcanza **`10.131 dB`** a `2.38 bpw` (medido en `quant_v3_manifest.json`), y el residuo SVD32 preserva los estados ligados de mayor valor singular. Frente a cuantización uniforme sin rotación ($c_{\mathrm{base}} = 4.0$, $c_{\mathrm{rot}} = 1.0$):
  $$\Delta b_{\mathrm{ganancia}} = \frac{1}{2}\log_2\!\left(\frac{c_{\mathrm{base}}}{c_{\mathrm{rot}}}\right) \approx \mathbf{0.75\text{--}1.00\;\mathrm{bpw}}$$
  desplazando la curva de Pareto hacia la izquierda en **`~2.5–3.3 GB`** en un modelo de 27B (y decenas de GB en modelos de 100B–750B).

### 3.2 Derivación KKT en Forma Cerrada (Water-Filling)

Minimizando el Lagrangiano $\mathcal{L}(\theta, \lambda) = \Delta\mathrm{KL}(\theta) + \lambda\, M_{\mathrm{VRAM}}(\theta)$ con multiplicador $\lambda > 0$ ($\mathrm{nats/GB}$), la condición $\frac{\partial\mathcal{L}}{\partial b_i} = 0$ cancela exactamente $N_i$ en ambos miembros y arroja la solución cerrada:

$$\boxed{b_i^*(\lambda) = \operatorname{clip}_{[b_i^{\min},\, 16]}\!\left[\frac{1}{2}\log_2\!\left(\frac{16\times 10^9 \ln 2 \cdot S_i \cdot c_{\mathrm{rot}, i}}{\lambda}\right)\right]}$$

con el **Invariante Solitónico de Brecha Inter-Zona** (independiente de $\lambda$ en el régimen interior):
$$\boxed{b_i^*(\lambda) - b_j^*(\lambda) = \frac{1}{2}\log_2\!\left(\frac{S_i\, c_{\mathrm{rot}, i}}{S_j\, c_{\mathrm{rot}, j}}\right) \implies b_2^* - b_3^* \approx +1.28\text{ a }+1.50\,\mathrm{b},\quad b_4^* - b_2^* \approx +2.21\,\mathrm{b}}$$

---

## 4. Rodilla Espectral de TransMLA $c_{\mathrm{kv}}^*(\lambda)$

Para el rango normalizado $u = c_{\mathrm{kv}} / c_{\mathrm{kv}}^{\max} \in (0, 1]$, la energía de la cola espectral calibrada sobre `perfil_27b_espectral.json` y `export_report.json` (`retE = 0.9940` en 27B a $c_{\mathrm{kv}} = 768$, `retE = 0.9935` en el modelo de validación 0.8B a $c_{\mathrm{kv}} = 384$) sigue:

$$\varepsilon_{\mathrm{MLA}}(u) = (1 - u)^{1.5}\, e^{-9.8\, u}, \qquad \Delta\mathrm{KL}_{\mathrm{MLA}}(c_{\mathrm{kv}}) = \kappa_{\mathrm{MLA}}\,\frac{L_{\mathrm{FA}}}{6}\,\varepsilon_{\mathrm{MLA}}(u), \qquad \kappa_{\mathrm{MLA}} = 2.04$$

En el óptimo KKT $\frac{\partial\mathcal{L}}{\partial c_{\mathrm{kv}}} = 0$, $L_{\mathrm{FA}}$ se cancela y resulta:

$$\boxed{-\varepsilon_{\mathrm{MLA}}'(u^*)\,\frac{\kappa_{\mathrm{MLA}}}{6\, c_{\mathrm{kv}}^{\max}} = \lambda\;\frac{B \cdot (L_{\mathrm{kv}}^{\mathrm{FA}}/L_{\mathrm{FA}}) \cdot T_{\mathrm{eff}}(T_{\mathrm{ctx}}) \cdot (q_{\mathrm{kv}}/8)}{10^9}}$$

**Corolario de contexto y concurrencia:** Al crecer $T_{\mathrm{ctx}}$ o $B$, el miembro derecho crece linealmente en $B\cdot T_{\mathrm{eff}}$, forzando al óptimo $c_{\mathrm{kv}}^*$ a desplazarse hacia abajo automáticamente (comprimiendo más el KV cache cuando domina la memoria y preservándolo cerca de $c_{\mathrm{kv}}^{\max}$ en contextos cortos). En modelos con **MLA nativo** (`DeepSeek-V4`, `GLM-5.4`, `Mistral-Large-3`, `Kimi-K3.1`), $c_{\mathrm{kv}}^{\max} = 512$ con **$\Delta\mathrm{KL}_{\mathrm{MLA}} = 0$** de base.

---

## 5. Pisos Físicos Duros (*Estados Ligados Incompresibles*)

1. **Estado GDN / SSM en FP32 obligatorio (`144.0 MiB` en 27B) y Acantilado FP16 a `1,419` tokens:**
   En IEEE-754 FP16 ($u_{16} = 2^{-11}$), toda cabeza lenta con $\alpha_t > \alpha_{\mathrm{crit}}^{\mathrm{FP16}} = 1 - 2^{-12} = 0.999755859375$ se redondea a exacto $1.0$ (**`100.0%` de estancamiento** verificado en `f0_27b_causal_report.json` sobre las 48 capas GDN reales de `Qwen3.8-27B`), imponiendo una vida media máxima de:
   $$T_{1/2}^{\max,\mathrm{FP16}} = \frac{\ln 2}{-\ln(1 - 2^{-11})} = \mathbf{1{,}419.2\;\mathrm{tokens}}$$
   Asimismo, cuantizar `in_proj_a/b` a W4 produce una deriva acumulada medida de $\overline{|\Delta g|} = 63.32$ ($\max = 9{,}038.4$), por lo que permanecen protegidos en Zona 1 (FP16/W8).
2. **Subespacio RoPE PESQ (`w_qk_rope >= W8`):** Cuesta solo `146.9 MB` en 27B (`0.55%`) y entrega **`+2.61 dB` (HLE) a `+2.90 dB` (Visión)** de SNR en llaves MRoPE (`1.37×–1.42×` menos error L2).
3. **Notch de Capa 7 canal `#3994` (Regla $H_N$):** Excluido de la rotación Hadamard (`all_notches_exact_match: true` en `eval_27b_v3_1gpu_report.json`).
4. **Zona 1 FP32 (`A_log`, `dt_bias`, `conv1d`, RMSNorms):** Apenas `10.58 MB` en 27B; la corrección Newton sobre `dt_bias` reduce la deriva máxima desde `1.93e-3` a **`2.66e-15`**.
5. **Poda estructural agresiva (`SliceGPT + BI + MoE`) fuera de la frontera zero-shot:** Eliminar dimensiones ocultas y capas completas introduce error de proyección irreversible fuera de la ley $2^{-2b}$; sin destilación masiva multi-billón-token (`A2`), produce un colapso de calidad muy por encima de la frontera de cuantización pura.[^calib08b]

---

## 6. Rodilla de Pareto, Calibración Real y Catálogo Dic-2026 (19 Modelos)

### 6.1 Ecuación de la Rodilla de Curvatura Máxima

Eliminando $\lambda$ en el régimen interior, $\Delta\mathrm{KL}^*(M) = \Delta\mathrm{KL}_{\mathrm{ref}}\exp(-\alpha(M - M_{\mathrm{ref}}))$ con $\alpha = \frac{16\times 10^9\ln 2}{N_{\mathrm{act}}}$. La curvatura geométrica en coordenadas normalizadas $(m = M / (0.25\,M_{\mathrm{BF16}}),\; d = \Delta\mathrm{KL}/1.0)$ alcanza su máximo exacto en $|d'(m^*)| = 1/\sqrt{2}$:

$$\boxed{-\frac{\partial\,\Delta\mathrm{KL}}{\partial M_{\mathrm{VRAM}}}\bigg|_{M^*} = \lambda_{\mathrm{rodilla}} = \frac{1}{\sqrt{2}\cdot 0.25\, M_{\mathrm{BF16}}}, \qquad \Delta\mathrm{KL}_{\mathrm{rodilla}} = \frac{\lambda_{\mathrm{rodilla}}}{\alpha}}$$

### 6.2 Calibración Empírica vs. Predicción Teórica (`Qwen3.8-27B`, Verificación CPU `<2%`)

| Checkpoint Real Medido (`Qwen3.8-27B`) | Configuración | Pesos Medidos | Pesos Teóricos | Error VRAM | $\Delta\mathrm{KL}$ Medido | $\Delta\mathrm{KL}$ Teórico | $Q_{\mathrm{ret}} = 100 e^{-\mathrm{KL}}$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Qwen3.8-27B` BF16 Base** | BF16 intacto (`26,895,998,464` params) | `53.7920 GB` | `53.7920 GB` | **`0.00%`** | `0.0000 nats` | `0.0000 nats` | `100.0%` |
| **`idiotsavant-soliton-w4a8`** | W4A8_CT G64 uniforme (sin Hadamard/PESQ) + BF16 vocab + TransMLA `768` | `18.2482 GB` | `18.0342 GB` | **`1.17%`** | `0.7502 nats` | `0.7460 nats` | `47.2%` (`top1 = 80.5%`, ruido `A8` + sin PESQ) |
| **`soliton_v3_1gpu`** (`single_gpu_equilibrado`) | Z1 FP32/FP16/PESQ-W8 + Z2 W4 RA-GPTQ + Z3 mix W4/W3-Lloyd/W2-E8+SVD32 + Z4 W8 | **`12.8049 GB`** | **`12.8576 GB`** | **`0.41%`** | **`0.2329 nats`** | **`0.2451 nats`** | **`79.2%`** (`top1 = 71.0%`, `top5 = 94.0%`, `h_cos = 0.971`) |
| **Óptimo KKT — 1× RTX 3090 (Rodilla)** | $(b_2^*, b_3^*, b_4^*, c_{\mathrm{kv}}^*) = (4.44, 3.16, 6.65, 1088)$ @ 32K FP8 | — | **`13.91 GB`** *(16.04 GB tot)* | — | — | **`0.1342 nats`** | **`87.4%`** (~8.0 GB libres en 1× 3090) |
| **Óptimo KKT — 2× RTX 3090 (Alta Calidad)** | $(b_2^*, b_3^*, b_4^*, c_{\mathrm{kv}}^*) = (5.27, 3.99, 7.48, 1248)$ @ 32K FP8 | — | **`16.61 GB`** *(10.01 GB/GPU)* | — | — | **`0.0450 nats`** | **`95.6%`** (~14.0 GB/GPU libres en TP=2) |

### 6.3 Catálogo Frontera HuggingFace Dic-2026 (19 Modelos — Solución KKT Exacta @ $T_{\mathrm{ctx}} = 32\mathrm{K}, B = 1, \Delta\mathrm{KL} = 0.20$)

Todos los números de la siguiente tabla coinciden exactamente con el motor JavaScript verificado en [`simulador_pareto_vram.html`](simulador_pareto_vram.html) (con Engram en RAM/NVMe para `DeepSeek-V4.1-Flash` y FP8 KV):

| # | Modelo (HuggingFace ID) | Arquitectura | Params (Tot / Act) | Ctx Máx | BF16 Pesos | Soliton KKT Pesos | Soliton Total VRAM (32K) | Comp. KV | Hardware Recomendado |
| :-: | :--- | :--- | ---: | :-: | ---: | ---: | ---: | :-: | :--- |
| 1 | **`Qwen/Qwen3.8-27B` ★** | GDN+FA 3:1 *(Calibrado Real)* | `26.9B` denso | `256K` | `53.8 GB` | **`13.01 GB`** | **`15.10 GB`** | `3.2×` | **1× RTX 3090 (24 GB)** |
| 2 | `Qwen/Qwen4-35B-A3B` | GDN+QSA+MoE 256e (PLE) | `34.7B / 3.5B` | `1M` | `69.3 GB` | `17.67 GB` | `18.68 GB` | `2.9×` | **1× RTX 3090 (24 GB)** |
| 3 | `Qwen/Qwen3.8-Flash-Next` | GDN+FA+MoE 512e (PLE) | `125B / 6.6B` | `256K` | `250.1 GB` | `58.58 GB` | `59.82 GB` | `2.6×` | **4× RTX 3090 (96 GB)** |
| 4 | `Qwen/Qwen3.8-2.4T-A95B` | GDN+FA+MoE 512e | `2.42T / 95.3B` | `256K` | `4,840 GB` | `826.2 GB` | `830.0 GB` | `2.2×` | Multi-Nodo H100/B200 |
| 5 | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | CSA2+MLA+Engram 196B *(RAM)* | `549B / 14.3B` | `1M` | `1,099 GB` | `199.5 GB` | `201.2 GB` | `7.1×` | **8× H100 (640 GB)** |
| 6 | `deepseek-ai/DeepSeek-V4-Pro-0813` | MLA + MoE 384e | `1.49T / 41.4B` | `1M` | `2,979 GB` | `508.9 GB` | `511.6 GB` | `3.8×` | **8× H100 (640 GB)** |
| 7 | `zai-org/GLM-5.4` | Loop 78→106L + DSA/MLA | `738B / 36.0B` | `1M` | `1,476 GB` | `270.8 GB` | `274.0 GB` | `96×` | **8× H100 (640 GB)** |
| 8 | `zai-org/GLM-5.3-Flash` | Híbrido Linear+DSA (mHC) | `310B / 14.3B` | `1M` | `620.6 GB` | `116.6 GB` | `118.0 GB` | `102×` | **8× H100 (640 GB)** |
| 9 | `zai-org/GLM-5.3` | DSA + MLA + MoE 256e | `738B / 36.0B` | `1M` | `1,476 GB` | `270.8 GB` | `273.6 GB` | `96×` | **8× H100 (640 GB)** |
| 10 | `mistralai/Devstral-Small-2-24B-Instruct-2512` | Denso GQA | `23.6B` denso | `384K` | `47.1 GB` | `10.83 GB` | `13.77 GB` | `3.2×` | **1× RTX 3090 (24 GB)** |
| 11 | `mistralai/Devstral-2-123B-Instruct-2512` | Denso GQA 123B | `125B` denso | `256K` | `250.1 GB` | `59.10 GB` | `65.35 GB` | `2.7×` | **4× RTX 3090 (96 GB)** |
| 12 | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | MQA + MoE 512e | `86.9B / 7.3B` | `1M` | `173.8 GB` | `43.43 GB` | `45.32 GB` | `2.5×` | **2× RTX 3090 (48 GB)** |
| 13 | `mistralai/NemoChonk-Flash-422B-A24B-Preview` | MQA + MoE 512e | `406B / 27.2B` | `1M` | `812.6 GB` | `192.9 GB` | `195.7 GB` | `2.1×` | **8× H100 (640 GB)** |
| 14 | `mistralai/Mistral-Large-3-675B-Instruct-2512` | MLA + MoE 128e | `673B / 39.9B` | `288K` | `1,347 GB` | `236.0 GB` | `238.6 GB` | `192×` | **8× H100 (640 GB)** |
| 15 | `moonshotai/Kimi-K3.1-Pro` | Kimi-Linear+MLA+MoE 896e | `5.48T / 133B` | `1M` | `10,962 GB` | `1,745 GB` | `1,748 GB` | `128×` | Multi-Nodo H100/B200 |
| 16 | `MiniMaxAI/MiniMax-M3.1-Flash` | GQA + MoE 128e | `447B / 25.9B` | `1M` | `894.4 GB` | `162.8 GB` | `166.1 GB` | `2.3×` | **8× H100 (640 GB)** |
| 17 | `google/gemma-4-26B-A4B-it` | SWA 5:1 + MoE 128e | `25.2B / 3.7B` | `256K` | `50.3 GB` | `12.25 GB` | `13.64 GB` | `15.1×` | **1× RTX 3090 (24 GB)** |
| 18 | `google/gemma-4-31B-it` | Denso SWA 5:1 | `30.1B` denso | `256K` | `60.3 GB` | `16.03 GB` | `19.36 GB` | `16.0×` | **1× RTX 3090 (24 GB)** |
| 19 | `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` | Nemotron-H (Mamba2+MoE) | `31.5B / 3.5B` | `1M` | `63.0 GB` | `13.35 GB` | `14.30 GB` | `2.9×` | **1× RTX 3090 (24 GB)** |

---

[^calib08b]: **Nota de validación experimental a escala reducida (0.8B, fuera del catálogo frontera):** Durante las pruebas controladas internas sobre un modelo híbrido de 0.8B (`18 GDN + 6 FA`, `1.5048 GB` en BF16), verificamos adicionalmente dos leyes del modelo teórico: **(a)** TransMLA $c_{\mathrm{kv}}=384$ (`2.0×` compresión KV, `retE = 0.9935`) arrojó $\Delta\mathrm{KL} = 0.01321\;\mathrm{nats}$ (`top1 = 94.73%`, `hidden_cos = 0.9958`) frente a la predicción teórica de `0.01318 nats` (error `0.2%`); y **(b)** la poda estructural agresiva *Profile B* (`SliceGPT 1024→896` + poda BI `24→20` capas + MoE 12 expertos, `-23.05%` tamaño hasta `1.1579 GB`) rompió la frontera zero-shot con $\Delta\mathrm{KL} = 2.2495\;\mathrm{nats}$ (`top1 = 14.06%`) y sobreajustó tras 150 pasos de *healing* con corpus pequeño (`train KL = 0.0318` vs. `held-out KL = 3.6255`, `top1 = 11.20%`), confirmando que la poda estructural exige destilación masiva (`A2`).
