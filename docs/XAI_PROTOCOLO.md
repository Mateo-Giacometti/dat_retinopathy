# Protocolo pre-registrado — Evaluación XAI (X0/X1)

> **Fecha**: 2026-10-22 · **Estado**: pre-registrado antes de ejecutar X0 · **Ámbito**: explicabilidad de `checkpoints/dat_tiny_512/best.pt` (DAT-Tiny @512)
> **Regla**: este documento se escribe antes de mirar resultados. Cualquier cambio posterior se agrega como “Enmienda” con fecha y motivo; no se reescribe el protocolo original.

## 1. Pregunta

¿Deform-CAM es una explicación **fiel** al modelo y **útil** para localizar lesiones, o solo un mapa que a veces cae dentro de la lesión?

Preguntas secundarias:

1. ¿Qué método (nativo vs post-hoc) concentra más atribución en lesiones?
2. ¿Los mapas dependen realmente de los pesos del modelo?
3. ¿Son estables ante transformaciones clinicamente plausibles (flip, ruido, JPEG)?
4. ¿La explicación coincide con la máscara del segmentador independiente?

## 2. Hipótesis

- **H0.1**: `density_cam` supera a Grad-CAM++ en localización (PG/EPG) pero no necesariamente en fidelidad.
- **H0.2**: IG tendrá mejor PG pero peor costo y estabilidad.
- **H0.3**: los mapas nativos pasarán los sanity checks (dependen de los pesos) y serán más estables que los post-hoc.
- **H1.1**: ponderar la atención por el gradiente de la clase mejora EPG y fidelidad sin perder PG.
- **H1.2**: propagar la densidad entre bloques (rollout residual) mejora estabilidad y coherencia espacial.
- **H1.3**: la magnitud de los offsets se alinea con lesiones (DAS > azar), especialmente en MA.

## 3. Datos

| Dataset | Imágenes | Subsets | Máscaras | Uso |
|---|---|---|---|---|
| IDRiD | 81 (57 con RD≥1) | todas; RD≥1; correctamente clasificadas | `idrid_masks_512/{ALL,MA,HE,EX,SE}` | benchmark principal |
| DDR test | 225 | todas | `ddr_masks_512/{ALL,MA,HE,EX,SE}` | benchmark externo |

- IDRiD: imagen `data/processed/idrid_512/{name}.jpg`; nivel desde `data/splits/idrid_seg.csv`.
- DDR: imagen `data/processed/ddr_seg_512/{name}.jpg`; IDs desde `data/splits/seg_fullres_test.csv` (dataset=`ddr`).
- DDR no tiene labels de grading unibles al nombre de la lesión en el CSV local; por eso **no** se reporta el subset “correctamente clasificadas” en DDR. Se reporta “todas” y se declara la limitación.
- No se usan otras fuentes en la tabla principal: e-ophtha solo tiene MA/EX; MAPLES tiene anotación parcial/CWS→SE; TJDR es ruidoso; Retinal-Lesions es grueso; FGADR sigue pendiente; APTOS/Messidor/EyePACS no tienen máscaras. Un chequeo exploratorio en e-ophtha/TJDR puede agregarse como `X0-ext`, fuera de los criterios de éxito.

## 4. Métodos

| ID | Método | Tipo | Implementación |
|---|---|---|---|
| M1 | `density` | nativo | `src/xai/deform_cam.py` |
| M2 | `density_cam` | nativo | `src/xai/deform_cam.py` |
| M3 | Grad-CAM++ | post-hoc | `src/xai/gradcam.py` |
| M4 | Integrated Gradients | post-hoc | `src/xai/gradcam.py` (25 pasos) |
| M5 | HiResCAM | post-hoc | nuevo en `src/xai/gradcam.py` |
| M6 | Random map | control | mapa aleatorio con la misma distribución espacial |
| M7 | Center Gaussian | control | prior central (baseline de sesgo) |

Score-CAM queda fuera del protocolo primario por costo (muchos forwards). Si se corre, será en un subset de 50 imágenes y marcado como exploratorio.

## 5. Métricas

### 5.1 Primarias (pre-registradas)

| Métrica | Definición | Dirección |
|---|---|---|
| **EPG** | fracción de la masa del mapa dentro de la máscara de lesión | ↑ mejor |
| **Deletion AUC** | AUC de P(clase predicha) al reemplazar top-k por blur, k=0..100% | ↓ mejor |
| **Insertion AUC** | AUC de P(clase predicha) al insertar top-k sobre blur | ↑ mejor |
| **ROAD** | deletion con imputación noisy-linear; 100 imágenes, 50 pasos | ↓ mejor |

### 5.2 Secundarias / exploratorias

- PG (píxel máximo dentro de lesión).
- Dice/IoU del mapa binarizado al top-1/5/10/20% contra la máscara.
- Lesion coverage: fracción de componentes conectados de la lesión tocados por el top-k%.
- AOPC derivado de deletion.
- Sanity: Spearman/SSIM entre mapas del modelo entrenado y del modelo con pesos randomizados.
- Estabilidad: Spearman bajo flip H/V, ruido gaussiano (σ=0.02 en [0,1]) y JPEG q=70.
- Runtime: segundos/imagen.

### 5.3 Definiciones operativas

- **Mapa**: float [0,1], 512×512, normalizado por su máximo.
- **Máscara**: unión de MA+HE+EX+SE (`ALL`); para métricas por lesión se usa el canal correspondiente.
- **Top-k%**: umbral en el percentil `100-k` del mapa; se binariza.
- **Deletion**: `x_del = x * (1-M) + blur(x) * M`, con `M` = top-k% del mapa. `blur` = GaussianBlur σ=15 sobre la imagen RGB 512. Se evalúa P(clase predicha) en el modelo.
- **Insertion**: `x_ins = blur(x) * (1-M) + x * M`; mismo orden top-k.
- **ROAD**: imputación noisy-linear (promedio de vecinos + ruido) en lugar de blur; se implementa una versión ligera y se documenta como aproximación al método original.
- **Correctamente clasificadas**: `argmax(logits) == level` (solo IDRiD).
- **Bootstrap**: 2000 réplicas por imagen; IC95% percentil. DDR sin ID de paciente → bootstrap por imagen, declarado.

## 6. Análisis estadístico

- Para cada método y dataset: media, IC95%, n.
- Comparaciones primarias: cada baseline vs `density_cam` en EPG, Deletion, Insertion y ROAD; bootstrap pareado por imagen; corrección Holm dentro de cada métrica.
- No se reporta “significativo” sin IC y tamaño de efecto.
- Los resultados negativos se reportan igual que los positivos.

## 7. Criterios de X0

X0 es un baseline, no un éxito/fracaso. Se cierra cuando:

- existen mapas cacheados para todos los métodos/datasets;
- `x0_report.json` contiene todas las métricas, `n`, IC y runtime;
- están las curvas deletion/insertion y sanity checks;
- `docs/XAI_EVALUACION.md` responde las preguntas de la sección 1;
- `docs/REGISTRO_EXPERIMENTOS.md` tiene la sección X0.

**Gate**: sin X0 cerrado no se ejecuta X1.

## 8. X1 — Deform-CAM v2

### 8.1 Componentes

| ID | Componente | Definición |
|---|---|---|
| A | Gradient-weighted attention | `w_l = relu(∂s_c/∂a_l * a_l)` (y variante `relu(∂s_c/∂a_l)`), splateada en `pos_l` |
| B | Deform-Rollout | `R_l = normalize((1-α)R_{l-1} + αD_l)`, α=0.5 |
| C | Offset field + DAS | `DAS_map = Σ_s w_s ||pos_s-ref_s|| / Σ_s w_s`; métricas `DAS_energy`, `DAS_ratio`, `DAS_MA` |
| D | Contrastivo | `relu(M_pred - λ M_alt)`, λ=1; `alt` = segunda clase |
| E | Multi-escala | stage 3 + stage 4 con pesos fijos 2:1 (y comparación uniforme) |
| F | Consistencia con segmentador | EffNet-B2+FPN `checkpoints/seg_abl_A2/best.pt`, sliding 256/128; IoU top-k%, energy overlap, discrepancia |

### 8.2 Secuencia y gate

1. **Etapa 1**: A+B+C. Se evalúa con todo X0.
2. **Gate**: si A+B+C mejora al menos **2 de 4 métricas primarias** vs X1-0, con IC pareado que excluya 0 en la dirección favorable, sin degradar PG >0.03 y sin superar 2× runtime, se continúa.
3. **Etapa 2**: D+E+F. Si no se cumple el gate, se documenta el negativo y se conserva `density_cam`.

### 8.3 Ablaciones

X1-0 (`density_cam`), X1-A, X1-B, X1-C, X1-D, X1-E, X1-F. Cada una con el protocolo X0 completo.

### 8.4 Criterio de éxito

Mejorar ≥2 de 4 métricas primarias con IC pareado favorable, PG no cae >0.03, runtime ≤2×. Si no, se declara negativo y no se cambia el método final.

## 9. Registro y reproducibilidad

- Seeds: 42 para mapas/ruido/JPEG; bootstrap 2026.
- Entorno: `dat-ret`, torch 2.13, RTX 4060 8 GB.
- Cada run guarda: git hash, checkpoint, dataset, método, seed, shape, tiempo, métricas, `n`.
- Artefactos: `checkpoints/dat_tiny_512/xai_v2/` (gitignored) con `maps/`, `x0_report.json`, `x1_report.json`, figuras.
- Documentación: `docs/XAI_EVALUACION.md` (resultados), `docs/REGISTRO_EXPERIMENTOS.md` (tabla), `HANDOVER.md` (estado).
- Comandos exactos en `docs/XAI_EVALUACION.md`.

## 10. Limitaciones declaradas

- IDRiD 81 es chico; los IC serán anchos.
- DDR no tiene labels de grading unibles; no hay subset “correcto” ni RD≥1.
- Las métricas de fidelidad dependen del baseline de perturbación; se reportan blur y ROAD.
- La implementación de ROAD es una aproximación; se documenta.
- La consistencia con el segmentador no es ground truth; es evidencia convergente.
- El estudio humano queda para después de X1 y no condiciona el gate técnico.

---

## Enmienda 1 — 2026-10-22 (antes de completar métricas X0)

**Motivo**: el cálculo de deletion/insertion sobre las 306 imágenes × 7 métodos × 50 pasos
implica ~218k forwards a 512² y excede el presupuesto de tiempo de la fase X0.

**Cambio pre-registrado** (se aplica antes de ver resultados de fidelidad):

1. **Localización** (PG, EPG, Dice/IoU top-k, coverage): todas las imágenes (IDRiD 81 + DDR 225).
2. **Fidelidad** (deletion/insertion/AOPC): subconjunto estratificado de **50 imágenes por dataset**
   (IDRiD estratificado por grado; DDR uniforme sobre el listado), **25 pasos**.
3. **ROAD**: 25 imágenes por dataset dentro del subconjunto de fidelidad, 25 pasos.
4. **Métodos de fidelidad**: `density`, `density_cam`, `gradcam++`, `hirescam`, `ig`.
   Los controles `random` y `center` se evalúan solo en localización.
5. **Sanity y estabilidad**: 20 imágenes para X0 (10 para X1), sin cambios.

El subconjunto y los pasos se guardan en `x0_report.json` (`meta.fidelity`) y en
`docs/XAI_EVALUACION.md`. No se cambiarán después de ver los resultados.

---

## Enmienda 2 — 2026-10-22 (post-ejecución X0, validez del modelo; números superseded por Enmienda 4)

> **Sin efecto en IDRiD desde la Enmienda 5**: las etiquetas estaban mal.

**Hallazgo**: el clasificador `dat_tiny_512/best.pt` tiene un domain shift severo
en IDRiD: accuracy 18/81 = 22.2%, QWK ≈ 0.002, y predice grado 3 en 57/81
imágenes. En DDR test (223/225 con label de `DR_grading.csv`) accuracy 62.3%,
QWK 0.475.

**Consecuencia**: los mapas X0 se generaron con `target=clase predicha`. En
IDRiD eso significa que `density_cam` explica mayormente la clase 3, no el grado
real. Las métricas de localización siguen siendo válidas como “¿la atención del
modelo cae en lesiones?”, pero **no** deben interpretarse como explicación del
grado verdadero ni como validación clínica.

**Análisis agregado (exploratorio, no cambia el gate)**:
- Se evaluó `target=grado real` en IDRiD para `density_cam`, Grad-CAM++ y
  HiResCAM. En las 81 imágenes: `density_cam` PG 0.284 / EPG 0.132 / Dice@10
  0.139; en RD≥1 (57): PG 0.404 / EPG 0.177 / Dice@10 0.185.
- El target predicho en RD≥1 da PG 0.491 / EPG 0.184 / Dice@10 0.196. La
  diferencia es moderada: la atención no es solo un artefacto de la clase
  incorrecta, pero el domain shift sigue siendo una limitación central.

**Decisión**: el gate X1 se mantiene sobre `target=clase predicha` (fidelidad a
la decisión del modelo). El análisis con `target=grado real` queda como
exploratorio y se reporta en `docs/XAI_EVALUACION.md`.

**Labels DDR**: `data/ddr/DR_grading.csv` cubre 223/225 imágenes del test; se
incorporan para accuracy/QWK y para el flag `correct`. El subset de fidelidad
DDR se mantiene uniforme (no estratificado) para preservar la comparación
pareada X0/X1; su distribución por grado se reporta como limitación.

---

## Enmienda 3 — 2026-10-22 (X0-bis: validez y subconjuntos)

**Objetivo**: reencuadrar la evaluación X0 considerando el domain shift de IDRiD.
X0-bis es descriptivo: **no cambia el método final, el checkpoint ni el gate de
X1**. Se pre-registra antes de ejecutar los análisis.

### Subconjuntos fijos

| Dataset | Subset | Uso |
|---|---|---|
| IDRiD | all (81) | descriptivo |
| IDRiD | RD≥1 (57) | **localización primaria IDRiD / stress test** |
| IDRiD | correct (18) | exploratorio (solo grados 2–3) |
| IDRiD | correct ∩ RD≥1 (18) | exploratorio |
| DDR | all con label (223) | localización/fidelidad descriptiva |
| DDR | correct (139) | **fidelidad primaria a la decisión** |
| DDR | RD≥1 (223) | localización |
| Fidelidad | subset X0 (50+50) | primaria, igual que X0 |

### Roles de benchmark

1. **DDR primario para fidelidad a la decisión**: 223 labels, 139 correctos,
   QWK 0.475.
2. **IDRiD RD≥1 primario para localización/stress test**: máscaras finas,
   57 imágenes, caveat de domain shift.
3. **IDRiD correct (18) solo exploratorio**: n chico y sesgo de grados 2–3.
4. No se mezclan subsets para elegir el resultado favorable: se reportan todos.

### Análisis

- Validez del clasificador: accuracy, QWK, confusión, recall y predicción
  dominante por grado.
- Métricas X0 por subset: PG, EPG, Dice@10%, coverage, deletion, insertion,
  ROAD, con IC bootstrap y comparaciones pareadas vs `density_cam`.
- Análisis por grado verdadero (0–4), marcando grado 0 como “sin lesiones”.
- **Oracle**: mapas con `target=grado verdadero` en IDRiD y DDR, comparados con
  `target=predicho` en localización.
- Estabilidad de ranking entre subsets (Spearman/Kendall descriptivo).
- Holm dentro de cada subset/métrica; todo el análisis de subsets es
  exploratorio/descriptivo, no confirmatorio.

### Criterio de cierre

- Tablas por subset/grado con n e IC.
- Oracle predicho vs verdadero.
- Tabla de estabilidad de ranking.
- Decisión de benchmark documentada.
- `docs/XAI_EVALUACION.md`, `docs/REGISTRO_EXPERIMENTOS.md` y `HANDOVER.md`
  actualizados.

**No se toca** `density_cam` ni el gate X1. X1-A/B/C sigue FAIL.

---

## Enmienda 4 — 2026-10-22 (corrección de labels IDRiD)

> **Corregida por la Enmienda 5**: el fix descripto acá siguió dejando grados mal.

**Bug encontrado después de X0-bis**: `scripts/prepare_idrid.py` concatenaba los
CSV de grading de train y test y normalizaba los IDs (`IDRiD_001` → `IDRiD_01`).
Como ambos CSV empiezan en `IDRiD_001`, los IDs de train colisionaban con los de
test y **42/81 labels de `idrid_seg.csv` quedaron mal**. Ejemplo: `IDRiD_29`
tenía label 0 (test) cuando su label de train es 2.

**Fix**: cada split de segmentación se mapea contra su propio CSV de grading
(`train` con train, `test` con test), con verificación de duplicados.
Distribución corregida: `[11, 4, 25, 19, 22]` para grados 0–4 (antes
`[24, 3, 23, 19, 12]`).

**Consecuencia**:
- La accuracy IDRiD corregida es **0.284** (23/81) y QWK ≈ **−0.045** en el
  pipeline X0 (`evaluate.py` da −0.064 por diferencias de inferencia bf16).
- El domain shift sigue siendo severo; la conclusión de Enmienda 2 se mantiene,
  pero **los números de Enmienda 2 quedan superseded**.
- Se regeneraron `idrid_seg.csv`, las métricas X0, la ablación X1, X0-bis y los
  mapas oracle. Los mapas `target=predicho` no cambiaron (la predicción no
  depende del label); los mapas `target=GT` sí se regeneraron.
- Los resultados X0/X1 previos a este fix no deben citarse.

---

## Enmienda 5 — 2026-12-17 (grado de IDRiD por contenido; corrige la Enmienda 4)

**Bug**: la Enmienda 4 siguió uniendo *Segmentation* y *Disease Grading* por número,
pero cada parte numera sus fotos por separado (`IDRiD_01` es `IDRiD_102`). De las 59
fotos que se pueden verificar, solo 26 tenían el grado correcto.

**Fix**: `scripts/match_idrid_labels.py` busca cada foto por contenido. Se identifican
60 de 81; se excluye `IDRiD_69`, que aparece con grados 4 y 3. Lista:
`configs/splits/idrid_seg_por_contenido.csv` (grados 2/3/4: 37/14/8).
`prepare_idrid.py` ya no une por número: `data/splits/idrid_seg.csv` conserva las 81 fotos
y deja vacío el grado de las 22 que no se pueden verificar. La versión incorrecta quedó en
`configs/splits/idrid_seg_enmienda4_incorrecto.csv`.

**Qué cambia del protocolo**:
- Lo que depende del grado en IDRiD usa solo esas 59 fotos. RD≥1 coincide con *all*.
- Lo que no depende del grado (localización con target predicho, X2) mantiene las 81.
- Mismos métodos, métricas, pasos, semillas, gate y tamaños de muestra.
- Se decidió después de ver los resultados anteriores: es una corrección de un error de
  datos, no un análisis pre-registrado.

**Consecuencia**: accuracy 0.559 y QWK 0.472. La Enmienda 2 (domain shift severo) y los
números de IDRiD que dependen del grado en las Enmiendas 2 a 4 quedan sin efecto. El
gate X1 sigue en FAIL 0/4. Detalle: `docs/XAI_EVALUACION.md`.
