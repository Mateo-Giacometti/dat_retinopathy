# Fundamentos teóricos — Deformable Attention Transformer para retinopatía diabética

> **Proyecto**: Clasificación y segmentación explicable de retinopatía diabética
> **Autor**: Mateo Giacometti · **Repo**: `dat_retinopathy`

Este documento reúne, en lenguaje pedagógico pero con el rigor necesario para un capítulo 2 de tesis, todos los módulos del sistema: clínica, datos, preprocesamiento, clasificación, Vision Transformers y DAT, explicabilidad (nativa y post-hoc), segmentación y evaluación.

---

## 1. Contexto clínico

La **retinopatía diabética (RD)** es una complicación microvascular de la diabetes que daña los capilares retinianos. Si no se detecta a tiempo puede causar ceguera irreversible. Es una de las primeras causas de ceguera en adultos productivos (20-70 años).

**Epidemiología relevante**: en Argentina ~12,7% de adultos tiene diabetes (ENFR 2019) → ~3,8 millones, de los cuales ~34,6% desarrolla RD. El screening con **retinografías** (fotos digitales del fondo de ojo) reduce el riesgo de discapacidad visual ~90%, pero requiere oftalmólogos concentrados en grandes ciudades.

**Grados de severidad (escala clínica de 5 clases, ordinal)**:

| Grado | Nombre | Significado |
|---|---|---|
| 0 | Sin RD | Retina sana |
| 1 | Leve | Microaneurismas aislados |
| 2 | Moderada | Hemorragias / exudados |
| 3 | Severa | Muchas hemorragias en 4 cuadrantes |
| 4 | Proliferativa | Neovascularización, riesgo de desprendimiento |

Es una variable **ordinal**: confundir 0 con 4 es clínicamente mucho más grave que confundir 2 con 3. Esto justifica métricas que penalicen la distancia.

**Lesiones asociadas** (lo que debe segmentar el modelo):

| Lesión | Abreviatura | Aspecto | Tamaño típico |
|---|---|---|---|
| Microaneurismas | MA | Puntos rojos diminutos | 3-8 px a 512² |
| Hemorragias | HE | Manchas rojas irregulares | 10-100 px |
| Exudados duros | EX (Hard) | Depósitos amarillo-blanquecinos brillantes | 20-200 px |
| Exudados blandos | SE (Soft, cotton-wool) | Manchas algodonosas pálidas | 30-300 px |

MA y HE son rojas (difíciles de distinguir entre sí); EX y SE son claras. Todas ocupan < 3% de la imagen → desbalance extremo a nivel de píxel.

---

## 2. Datasets

Todos públicos, sin recolección propia:

| Dataset | Imágenes | Uso en el proyecto | Característica clave |
|---|---|---|---|
| **EyePACS** (Kaggle DR) | 88,7k (35.126 etiquetadas para train) | Entrenamiento principal | Muy desbalanceado (73% clase 0), calidad heterogénea |
| **APTOS 2019** | 3.662 train + 1.928 test | Validación externa | Población India, mejor calidad promedio |
| **Messidor-2** | 1.748 | Validación externa | Población europea |
| **IDRiD** | 81 con máscaras + 516 con grading | Validación de segmentación y de Deform-CAM | Único con máscaras de las 4 lesiones + disco óptico |
| **DDR** | 12.524 grading + 608 con máscaras | Validación de segmentación | Subconjunto con máscaras: 383 train + 225 test |

---

## 3. Preprocesamiento de imágenes médicas

Las retinografías crudas traen: bordes negros variables, apertura circular distinta por cámara, reflejos, iluminación heterogénea. Sin normalización la red no converge.

**Pipeline implementado** (`scripts/preprocess.py`, `scripts/prepare_seg_data.py`):

1.  **Recorte adaptativo de bordes negros**: umbral sobre el canal gris (`gray > 10`) → `findNonZero` → `boundingRect` del círculo útil + padding 2%. Elimina el fondo negro.
    - Pitfall: si el crop es muy ajustado puede recortar lesiones en el borde → para segmentación full-res se expande la caja para incluir toda lesión.
2.  **Ecualización CLAHE en el canal verde**: el verde tiene mayor contraste vascular/lesiones. `CLAHE(clipLimit=2.0, tile=8×8)` sobre `G` de `BGR` → `merge(B, G_clahe, R)`.
3.  **Resize**: a 512² para clasificación (equilibrio VRAM/precisión) o a resolución original para segmentación por parches.

Cache en `data/processed/` (JPEG q90 para imágenes, PNG o `.npy` para máscaras). El split train/val es **por paciente** (`10_left`/`10_right` comparten paciente → `StratifiedGroupKFold`).

---

## 4. Clasificación

### 4.1 Formulación

Entrada: retinografía `x ∈ ℝ^{3×H×W}`. Salida: distribución `p ∈ Δ⁴` (simplex de 5 clases) → `ŷ = argmax(p) ∈ {0,…,4}`.

Es un problema **ordinal** (las clases tienen orden), aunque se entrena como clasificación multi-clase con softmax. La ordinalidad se evalúa con QWK y se puede explotar con pérdidas ordinales (CORAL/CORN, MSE como regresión).

### 4.2 Métricas

**Accuracy** es engañosa con desbalance (73% clase 0). Se usan:

*   **QWK — Quadratic Weighted Kappa** (métrica principal de la tesis, objetivo ≥ 0.82):
    ```
    κ = 1 - Σ wᵢⱼ·oᵢⱼ / Σ wᵢⱼ·eᵢⱼ ,   wᵢⱼ = (i-j)² / (C-1)²
    ```
    `o` = matriz de confusión observada, `e` = esperada por azar, `w` penaliza cuadráticamente la distancia. Confundir 0↔4 pesa 16× más que 2↔3. Rango [-1,1]; 0 = azar, 1 = perfecto.

*   **AUC** (Area Under ROC):
    *   `AUC macro OVR`: promedio de AUC one-vs-rest de las 5 clases.
    *   `AUC referible`: binario "derivable" (grados 2,3,4 vs 0,1) — la métrica clínica de screening. Objetivo ≥ 0.90.

*   **Sensibilidad / Especificidad por clase**: de la matriz de confusión, `TP/(TP+FN)` y `TN/(TN+FP)`.

### 4.3 Pérdidas

*   **Cross-Entropy** (baseline): `CE = -log p_y`.
*   **Focal Loss** (`src/models/losses.py:7`, Lin 2017): `FL = α·(1-p_y)^γ · CE`. `γ=2` de-pondera ejemplos fáciles (clase 0 mayoritaria) y concentra el gradiente en los difíciles. `α` opcional por frecuencia inversa.
*   **Ordinales**: CORAL/CORN (K-1 clasificadores binarios con consistencia de rango), MSE como regresión al grado + redondeo. Pueden subir QWK ~2%.

### 4.4 Arquitecturas — del CNN al DAT

*   **CNNs (Inception-v3, EfficientNet)**: campo receptivo local (convoluciones en vecindades). Buenas en textura local, malas en correlacionar lesiones dispersas por toda la retina.
*   **Vision Transformers (ViT)**: dividen la imagen en parches y hacen auto-atención global (`Q·K/√d`). Capturan contexto global desde la primera capa, pero con costo `O(N²)` (N = nº de parches) → inviable en alta resolución clínica.
*   **Variantes eficientes**: Swin (ventanas desplazadas), TOViT, DR-MobileViT — reducen FLOPs con atención dispersa pero rígida.

---

## 5. Deformable Attention Transformer (DAT)

### 5.1 Motivación

Swin es eficiente pero rígido (ventanas fijas); ViT es expresivo pero cuadrático. **DAT** (Xia et al., CVPR 2022) aprende **dónde** atender de forma dispersa y adaptativa, concentrando el cómputo en regiones de alta entropía (lesiones).

### 5.2 Mecanismo

Por bloque deformable (`src/models/vendor/dat/dat_blocks.py:213`):

1.  **Referencia**: grilla uniforme `Hk×Wk` (ej. stage 3: 32×32) normalizada a `[-1,1]` — `_get_ref_points`.
2.  **Offset**: `Δ = tanh(Conv_offset(Q)) · (1/Hk) · offset_range_factor` — vector aprendido por query, dependiente de la imagen.
3.  **Punto deformado**: `pos = referencia + Δ` (continuo, en `[-1,1]`).
4.  **Muestreo**: `keys/values = grid_sample(imagen, pos)` bilineal → `[B·g, Cg, Hk, Wk]`.
5.  **Atención**: `attn = softmax(Q·K/√d) [B·heads, Q, S]`, `S=Hk·Wk`.

Cada query atiende solo a `S` puntos deformados, no a todos los `H·W`. Complejidad sub-cuadrática, campo receptivo fluido.

### 5.3 Puntos de atención

Son los `pos` (coordenadas deformadas) y sus pesos `attn`. Para una retinografía, los offsets empujan los `pos` hacia microaneurismas de 3 px — por eso su masa + `attn` es la base de Deform-CAM (`src/xai/deform_cam.py:1`).

### 5.4 Arquitectura DAT-Tiny vendorizada

Commit `797f187` de `LeapLabTHU/DAT`, sin dependencia `natten` (puramente `torch` + `timm`). Config (`src/models/model.py:8`):

```
dims [96,192,384,768], depths [2,2,6,2], heads [3,6,12,24]
stage_spec [['L','S'],['L','S'],['L','D','L','D','L','D'],['L','D']] → 4 bloques D
window_size=8 para 512² (feature maps 128/64/32/16 divisibles por 8)
```

`L` = atención local por ventanas, `S` = shift-window, `D` = deformable. Forward devuelve `(logits, positions, references)` — lo último es la materia prima de explicabilidad.

---

## 6. Explicabilidad

### 6.1 Post-hoc vs nativa

*   **Post-hoc**: truco externo con gradientes sobre un modelo ya entrenado. Estimación, no es el cómputo real.
*   **Nativa**: el propio mecanismo del modelo es la explicación. Matemáticamente fiel.

### 6.2 Deform-CAM (nativo, contribución de la tesis)

**Variante `density` — "¿dónde mira?"** (`src/xai/deform_cam.py:63`):
`w[s] = mean_heads(sum_queries(attn))` → splatting bilineal de `w` en `pos` sobre grilla 128×128 → combinación multi-bloque con pesos `(1,2,3,4)` → upsample a 512. Mapa difuso sobre disco/vasos.

**Variante `density_cam` — "¿qué de lo mirado justifica el grado 3?"** (`deform_cam.py:121`):
`cam = relu(w_clase · fmap_16×16)` (CAM del GAP+Linear) → `density_cam = (density * cam) / max`. La modulación hace que el máximo salte a la lesión.

Un forward, sin gradientes.

### 6.3 Grad-CAM++ (post-hoc, `src/xai/gradcam.py:28`)

Sobre el último feature map `A [768,16,16]`:

```
grad = ∂score_clase/∂A          # 1 backward
grad2 = grad² , grad3 = grad³
alpha = grad2 / (2·grad2 + sum(A·grad3))
w_c = sum(alpha * relu(grad))    # por canal
map = relu(sum w_c·A_c) → upsample a 512
```

Corrige a Grad-CAM (que promedia `grad`) para múltiples instancias pequeñas. Segundo orden, ruidoso, sufre gradient shattering en transformers → Pointing 0.19.

### 6.4 Integrated Gradients — IG (post-hoc, Captum)

Axiomático (Sensibilidad, Invarianza, Completitud: `sum(attr) = score(imagen)-score(baseline negra)`):

```
attr = (imagen - negra) * ∫₀¹ grad(score(negra + α·(imagen-negra))) dα  ≈ 20 pasos
```

20 forwards+backwards → 20× más caro. Muy puntual (Pointing 0.74) pero disperso (Energy 0.14).

### 6.5 Métricas de explicabilidad (IDRiD, 81 imgs con máscaras)

*   **Pointing Game** (`scripts/eval_xai.py:28`): `hit = argmax(mapa) ∈ máscara_unión`. Tasa de acierto en [0,1]. Sin umbral.
*   **Energy Pointing Game**: `sum(mapa·máscara)/sum(mapa)`. Fracción de energía en lesiones.

| Método | Pointing | Energy | Tipo |
|---|---|---|---|
| Deform-CAM `density_cam` | **0.43→0.49** | **0.17→0.18** | nativo |
| IG | 0.74 | 0.14 | post-hoc |
| Grad-CAM++ | 0.20 | 0.07 | post-hoc |
| `density` (sin CAM) | 0.00 | 0.06 | nativo sin clase |

`density_cam` duplica a Grad-CAM++ en ambas; IG gana en Pointing por ser puntual.

---

## 7. Segmentación

### 7.1 Lesiones y métricas

Mismas 4 lesiones que en §1. **Métricas**:

*   **Dice** (`2|P∩G|/(|P|+|G|)`) — solapamiento. Principal de la tesis (objetivo 0.65).
*   **IoU** (`|P∩G|/|P∪G|`) — más estricto.
*   **AUPR** — área bajo curva precision-recall por clase (estándar en la literatura reciente).

Desbalance a nivel de píxel: lesiones < 3% de la imagen → accuracy es engañosa.

### 7.2 Arquitecturas

*   **U-Net**: encoder-decoder con skip connections.
*   **FPN** (`src/models/fpn.py:12`): laterales 1×1 → top-down → fusión → `upsample ×4` → head 3×3 + 1×1 a `n_classes` (1 binario, 5 multi-clase bg+4 lesiones). Es la FPN ligera de la propuesta.
*   **Patch-based**: extraer parches 256² de la imagen full-res (1728×2592 / 2848×4288) con muestreo lesion-centered 70% → densidad de lesión 60×. Entrenar, inferir con **sliding-window** stride 128 (promedio en solapados).

### 7.3 Pérdidas

*   **Dice**: `1 - Dice`, solo considera primer plano, robusto a desbalance pero colapsa a sub-predicción con lesiones muy pequeñas.
*   **Focal+Dice 60/40 multiclass** (`src/models/losses.py:41`, Multi-Res Stem 2026): `0.6·Dice_multiclass(softmax) + 0.4·Focal_CE(γ=2)`. Focal atiende ejemplos difíciles, Dice optimiza solapamiento.
*   Evitar Dice puro en lesiones diminutas (Andersen 2020: weighted-CE > Dice para MA).

### 7.4 Pseudo-máscaras y CRF

Propuesta: Deform-CAM `density_cam` → umbral percentil-99 → morfología → **pydensecrf** (CRF denso) → pseudo-máscara binaria → entrenar FPN.

**Hallazgo**: CRF denso **degrada** unarios extremadamente dispersos (frac >0.5 ≈ 0.03%) — la energía pairwise aplana el pico. Documentado como hallazgo negativo; se mantuvo el umbral por percentil sin CRF.

### 7.5 Resultados

| Modelo | mDice | MA | HE | EX | SE |
|---|---|---|---|---|---|
| Deform-CAM crudo | 0.022 | — | — | — | — |
| Multi-tarea 512² (pseudo) | 0.13 | — | — | — | — |
| **Patch EfficientNet-B2 + FPN** | **0.43** | 0.25 | 0.38 | 0.50 | 0.59 |
| Patch DAT-Tiny + FPN | 0.35 | 0.20 | 0.22 | 0.49 | 0.48 |

SOTA de referencia: DDFU-Net DDR 0.52 / IDRiD 0.70 (con miles de imágenes). Con 437 imágenes de entrenamiento, 0.43 es competitivo.

---

## 8. Evaluación y robustez

*   **Cross-dataset (zero-shot)**: entrenar en EyePACS, evaluar en APTOS y Messidor-2 sin re-entrenar. Mide generalización ante domain shift (cámara, iluminación, etnia).
*   **Equidad**: ΔAUC < 10 pp entre datasets.

---

## 9. Eficiencia y despliegue (Fases 4–5, pendientes)

*   Medir params, FLOPs, latencia por imagen en CPU/GPU local.
*   Exportar a **ONNX** (formato interoperable, inferencia sin GPU).
*   **Streamlit**: panel con grado + Deform-CAM + máscara.

---

## 10. Referencias clave

*   Xia et al., *Vision Transformer with Deformable Attention*, CVPR 2022 (DAT).
*   Lin et al., *Focal Loss*, ICCV 2017.
*   Chattopadhyay et al., *Grad-CAM++*, WACV 2018.
*   Sundararajan et al., *Axiomatic Attribution for Deep Networks* (IG), ICML 2017.
*   Porwal et al., *IDRiD*, 2018; Li et al., *DDR*, 2019.

---

*Documento vivo — ampliar con resultados de ONNX/Streamlit al cerrar Fases 4–5. No commitear (gitignored).*
