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
