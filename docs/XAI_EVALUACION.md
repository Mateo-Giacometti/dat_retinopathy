# Evaluación XAI — X0, X0-bis y X1

> Protocolo: `docs/XAI_PROTOCOLO.md` (Enmiendas 1–5).
> Este documento se completa después de cada fase. No se borran resultados negativos.
>
> **Aviso de versión (2026-12-17, Enmienda 5)**: los grados de IDRiD de la versión
> anterior estaban mal asignados, también después de la Enmienda 4. Todo lo que
> depende del grado en IDRiD se recalculó con las 59 fotos identificadas por
> contenido. Las tablas con n = 81 no usan el grado y siguen siendo válidas; cada
> una trae su control con n = 59. DDR no cambia.

## Estado

- [x] X0 — mapas + métricas + sanity + estabilidad
- [x] X0-bis — validez, subsets, por grado, oracle y ranking
- [x] X1 — A/B/C (gate **FAIL**; D/E/F no ejecutadas)
- [x] X2 — perturbación causal de lesiones
- [x] X3 — consistencia explicación–segmentación
- [ ] Revisión humana

## 1. Setup

| Item | Valor |
|---|---|
| Checkpoint | `checkpoints/dat_tiny_512/best.pt` |
| Segmentador (X1-F) | `checkpoints/seg_abl_A2/best.pt` |
| Git post-fix | `14052ba` (+ scripts X0-bis locales) |
| Entorno | `dat-ret` (torch 2.13) |
| GPU | RTX 4060 8 GB |
| Seeds | mapas 42; sanity 42; bootstrap 2026 |
| Artefactos | `checkpoints/dat_tiny_512/xai_v2/`; IDRiD con grado corregido: `xai_v3_idrid/` |
| Resumen versionado | `docs/registro/xai_idrid_recalculo.json` (publicado y recalculado, con IC) |

## 2. Corrección de labels IDRiD (Enmiendas 4 y 5)

IDRiD tiene dos partes que numeran las fotos por separado: *Segmentation* (81, con
máscaras) y *Disease Grading* (516, con grado). `IDRiD_01` de la primera es
`IDRiD_102` de la segunda. `scripts/prepare_idrid.py` las une por número.

- **Enmienda 4 (2026-10-22)**: corrigió una mezcla entre train y test, pero mantuvo
  la unión por número. Las etiquetas siguieron mal.
- **Enmienda 5 (2026-12-17)**: cada foto se busca por contenido
  (`scripts/match_idrid_labels.py`). Se identifican 60 de 81; una aparece con dos
  grados distintos y se excluye. Quedan **59**, de las que solo 26 tenían el grado
  correcto.

| Versión | n | Grados 0–4 | Accuracy | QWK |
|---|---:|---|---:|---:|
| Original (incorrecta) | 81 | 24 / 3 / 23 / 19 / 12 | 0.222 | 0.002 |
| Enmienda 4 (incorrecta) | 81 | 11 / 4 / 25 / 19 / 22 | 0.284 | −0.045 |
| **Enmienda 5 (por contenido)** | **59** | **0 / 0 / 37 / 14 / 8** | **0.559** | **0.472** |

Una señal de que las versiones anteriores estaban mal: asignaban grado 0 a fotos
que tienen al menos 23 lesiones anotadas.

## 3. X0 — baseline multi-métrica

### 3.1 Cobertura y validez

| Dataset | n | Accuracy | QWK | Correctos | RD≥1 | Fidelidad |
|---|---:|---:|---:|---:|---:|---:|
| IDRiD (grado por contenido) | 59 | 0.559 | 0.472 | 33 | 59 | 50 |
| DDR test | 223 | 0.623 | 0.475 | 139 | 223 | 50 |

IDRiD: 33/59 correctos (accuracy IC 0.424–0.678; QWK IC 0.282–0.624). El error es
hacia el grado 3: se predice 3 en 20 de 37 fotos de grado 2 y en 6 de 8 de grado 4.
No hay fotos de grado 0 ni 1, así que no mide el rango completo y su QWK no es
comparable con el de un conjunto con los cinco grados. DDR: 139/223 correctos;
predicción dominante grado 2 (104/163 del grado 2).

### 3.2 Localización

| Dataset | Método | n | PG ↑ | EPG ↑ | Dice@10% ↑ |
|---|---|---:|---:|---:|---:|
| IDRiD | density | 81 | 0.000 | 0.062 | 0.127 |
| IDRiD | **density_cam** | 81 | **0.432** | **0.174** | 0.184 |
| IDRiD | Grad-CAM++ | 81 | 0.198 | 0.075 | 0.163 |
| IDRiD | HiResCAM | 81 | 0.222 | 0.073 | 0.160 |
| IDRiD | IG | 81 | **0.741** | 0.137 | **0.205** |
| DDR | density | 225 | 0.000 | 0.030 | 0.058 |
| DDR | **density_cam** | 225 | 0.280 | **0.103** | 0.084 |
| DDR | Grad-CAM++ | 225 | 0.084 | 0.036 | 0.076 |
| DDR | HiResCAM | 225 | 0.080 | 0.036 | 0.076 |
| DDR | IG | 225 | **0.524** | 0.077 | **0.090** |

`density_cam` duplica a Grad-CAM++/HiResCAM en PG/EPG. IG gana PG y Dice@10%,
pero pierde EPG frente a `density_cam` (0.137 vs 0.174 IDRiD; 0.077 vs 0.103 DDR).

Esta tabla no usa el grado. Control con las 59 fotos de grado confirmado: mismo
orden, con PG/EPG de 0.390/0.165 para `density_cam`, 0.729/0.134 para IG,
0.170/0.071 para Grad-CAM++ y 0.186/0.070 para HiResCAM.

### 3.3 Fidelidad

| Dataset | Método | n | Deletion ↓ | Insertion ↑ | ROAD ↓ | AOPC ↑ |
|---|---|---:|---:|---:|---:|---:|
| IDRiD | density | 50 | 0.138 | 0.377 | 0.179 | 0.477 |
| IDRiD | **density_cam** | 50 | 0.125 | 0.447 | **0.119** | 0.489 |
| IDRiD | Grad-CAM++ | 50 | 0.189 | 0.520 | 0.143 | 0.427 |
| IDRiD | HiResCAM | 50 | 0.190 | 0.529 | 0.145 | 0.427 |
| IDRiD | IG | 50 | **0.099** | **0.522** | 0.188 | **0.514** |
| DDR | density | 50 | 0.221 | 0.353 | 0.270 | 0.397 |
| DDR | **density_cam** | 50 | 0.191 | 0.452 | 0.207 | 0.426 |
| DDR | Grad-CAM++ | 50 | 0.189 | **0.578** | 0.209 | 0.429 |
| DDR | HiResCAM | 50 | **0.186** | **0.580** | **0.202** | 0.431 |
| DDR | IG | 50 | 0.175 | 0.524 | 0.258 | **0.442** |

La fidelidad tampoco usa el grado, salvo para elegir las 50 fotos de IDRiD: la
muestra de esta tabla se estratificó con grados incorrectos, así que es una muestra
válida pero no estratificada. Con la muestra estratificada por el grado correcto:

| IDRiD, muestra corregida | Deletion ↓ (n=50) | Insertion ↑ (n=50) | ROAD ↓ (n=25) |
|---|---:|---:|---:|
| density | 0.135 | 0.360 | 0.188 |
| **density_cam** | 0.132 | 0.431 | **0.131** |
| Grad-CAM++ | 0.194 | 0.516 | 0.191 |
| HiResCAM | 0.195 | **0.524** | 0.190 |
| IG | **0.109** | 0.516 | 0.230 |

Lectura honesta:
- `density_cam` tiene el mejor **ROAD** en IDRiD con las dos muestras. La ventaja
  sobre Grad-CAM++ depende de la muestra: no es concluyente con la primera (+0.024
  [−0.046,+0.069]) y sí con la corregida (+0.060 [+0.015,+0.095], Holm 0.018). Con 25
  fotos, no conviene afirmarla con fuerza. Frente a IG es concluyente en ambos
  datasets. En DDR no hay diferencia con Grad-CAM++/HiResCAM.
- IG gana **deletion** en IDRiD y DDR. En insertion, HiResCAM, Grad-CAM++ e IG
  quedan muy cerca en IDRiD; en DDR ganan Grad-CAM++/HiResCAM.
- `density_cam` gana **EPG** y AOPC es competitivo. No hay ganador único.

### 3.4 Comparaciones vs `density_cam`

| Dataset | Método | ΔEPG | ΔDeletion | ΔInsertion | ΔROAD |
|---|---|---|---:|---:|---:|
| IDRiD | Grad-CAM++ | −0.099 [−0.113,−0.087] | +0.064 [+0.047,+0.081] | +0.073 [+0.054,+0.094] | +0.024 [−0.046,+0.069] |
| IDRiD | HiResCAM | −0.100 [−0.114,−0.088] | +0.065 [+0.047,+0.082] | +0.082 [+0.065,+0.102] | +0.026 [−0.042,+0.069] |
| IDRiD | IG | −0.037 [−0.050,−0.025] | −0.026 [−0.042,−0.011] | +0.075 [+0.054,+0.097] | +0.069 [+0.045,+0.095] |
| DDR | Grad-CAM++ | −0.068 [−0.076,−0.059] | −0.003 [−0.045,+0.035] | +0.127 [+0.104,+0.148] | +0.002 [−0.080,+0.071] |
| DDR | HiResCAM | −0.068 [−0.076,−0.059] | −0.005 [−0.047,+0.032] | +0.128 [+0.106,+0.150] | −0.005 [−0.085,+0.062] |
| DDR | IG | −0.027 [−0.035,−0.019] | −0.017 [−0.070,+0.031] | +0.072 [+0.042,+0.101] | +0.051 [+0.018,+0.083] |

Signo: Δ = método − `density_cam`; para deletion/ROAD negativo es mejor.
Bootstrap pareado 2000; Holm dentro de métrica. La ventaja EPG de `density_cam`
es robusta; la ventaja ROAD no siempre. Con las 59 fotos, ΔEPG en IDRiD es −0.094
[−0.109,−0.081] (Grad-CAM++), −0.095 [−0.110,−0.082] (HiResCAM) y −0.031
[−0.046,−0.017] (IG).

### 3.5 Sanity y estabilidad

| Método | Sanity Spearman ↓ | Flip H ↑ | Ruido ↑ | JPEG ↑ |
|---|---:|---:|---:|---:|
| density | −0.013 | 0.539 | 0.840 | 0.876 |
| **density_cam** | **0.047** | 0.768 | 0.860 | 0.879 |
| Grad-CAM++ | 0.398 | 0.963 | 0.904 | 0.905 |
| HiResCAM | 0.368 | 0.960 | 0.884 | 0.891 |
| IG | −0.018 | 0.747 | 0.667 | 0.761 |

`density_cam` depende fuertemente de los pesos (correlación casi nula con el
modelo random); Grad-CAM++/HiResCAM se parecen más al modelo random (0.37–0.40).
`density_cam` es más estable que IG, pero menos que Grad-CAM++/HiResCAM bajo flips.

### 3.6 Por lesión (IDRiD, EPG)

| Lesión | density_cam | IG | Grad-CAM++ | n |
|---|---:|---:|---:|---:|
| MA | 0.005 | 0.011 | 0.003 | 81 |
| HE | **0.094** | 0.066 | 0.038 | 80 |
| EX | **0.049** | 0.047 | 0.026 | 81 |
| SE | **0.054** | 0.025 | 0.018 | 40 |

`density_cam` concentra más energía en HE/EX/SE; MA sigue siendo su debilidad.

## 4. X0-bis — validez, subsets y oracle

### 4.1 Métricas por subset

**IDRiD, grado por contenido** (PG/EPG n=59/33; fidelidad 50/28; ROAD 25/16). Las 59
fotos son de grado 2 a 4, así que RD≥1 coincide con *all*:

| Subset | Método | PG ↑ | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ |
|---|---|---:|---:|---:|---:|---:|
| all = RD≥1 | density_cam | 0.390 | **0.165** | 0.132 | 0.431 | **0.131** |
| all = RD≥1 | Grad-CAM++ | 0.170 | 0.071 | 0.194 | **0.516** | 0.191 |
| all = RD≥1 | IG | **0.729** | 0.134 | **0.109** | **0.516** | 0.230 |
| correct | density_cam | 0.303 | **0.139** | 0.155 | 0.406 | **0.164** |
| correct | Grad-CAM++ | 0.273 | 0.061 | 0.224 | 0.491 | 0.237 |
| correct | IG | **0.727** | 0.118 | **0.146** | **0.496** | 0.269 |

**DDR** (PG/EPG n=223/139; fidelidad 50/34; ROAD 25/17):

| Subset | Método | PG ↑ | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ |
|---|---|---:|---:|---:|---:|---:|
| all | density_cam | 0.283 | **0.104** | 0.191 | 0.452 | **0.207** |
| all | IG | **0.529** | 0.077 | **0.175** | **0.524** | 0.258 |
| correct | density_cam | 0.273 | **0.107** | 0.222 | 0.467 | **0.237** |
| correct | IG | **0.496** | 0.076 | **0.173** | **0.541** | 0.281 |

- La ventaja de `density_cam` en **EPG** se mantiene en correctos, en ambos
  datasets.
- IG mantiene su ventaja en **PG** e **insertion** frente a `density_cam`. En
  deletion, la diferencia en IDRiD correct no es concluyente (−0.009
  [−0.033,+0.014]).
- En IDRiD correct, Grad-CAM++ ya no supera a `density_cam` en PG (0.273 vs 0.303).
  La inversión publicada antes (0.435 vs 0.261, n=23) salía de las etiquetas mal
  asignadas: con las mismas 59 fotos y las etiquetas viejas se repite (0.412 vs
  0.235, n=17). Con n=33 sigue siendo un subconjunto chico: **no usar para claims
  fuertes**.
- En DDR correct, ROAD ya no favorece significativamente a `density_cam`
  (0.237 vs 0.239 Grad-CAM++; IC cruza 0), pero sigue mejor que IG.

### 4.2 Estabilidad de ranking

Kendall τ entre subsets (5 métodos primarios):

| Dataset | Contraste | EPG | Dice@10 | PG | ROAD |
|---|---|---:|---:|---:|---:|
| IDRiD | all vs correct | 1.00 | 1.00 | 0.80 | 1.00 |
| DDR | all vs correct | 1.00 | 1.00 | 0.80 | 0.80 |

**EPG y Dice@10% son perfectamente estables** en todos los subsets. PG y ROAD lo
son un poco menos (0.80–1.00). La inestabilidad de PG publicada antes en IDRiD
correct (τ 0.40) salía de las etiquetas. El ranking para la tesis sigue
apoyándose en EPG/Dice.

### 4.3 Oracle: target predicho vs target grado verdadero

| Dataset | Subset | Método | PG pred | PG GT | EPG pred | EPG GT |
|---|---|---|---:|---:|---:|---:|
| IDRiD (59) | all = RD≥1 | density_cam | 0.390 | 0.407 | 0.165 | 0.163 |
| DDR | all | density_cam | 0.283 | 0.300 | 0.104 | 0.108 |
| IDRiD (59) | all = RD≥1 | IG | 0.729 | 0.780 | 0.134 | 0.133 |
| DDR | all | IG | 0.529 | 0.538 | 0.077 | 0.078 |

- En IDRiD, explicar el grado verdadero o el predicho da casi lo mismo: PG +0.017
  [0.000,+0.068], EPG −0.003 [−0.006,0.000]. La caída publicada antes (PG −0.111,
  n=81) incluía pedirle al modelo que explicara un grado equivocado: con las etiquetas
  viejas y las mismas 59 fotos es −0.068 [−0.153,0.000]. El resto viene de las 22
  fotos sin grado confiable.
- En DDR, GT y pred también son casi indistinguibles.
- Conclusión: la atención cae sobre lesiones tanto al explicar el grado predicho
  como el verdadero.

### 4.4 Decisión de benchmark

1. **DDR primario para fidelidad a la decisión** (223 labels, 139 correctos,
   QWK 0.475).
2. **IDRiD primario para localización/stress test** (81 imágenes con target
   predicho, que no necesita el grado; máscaras finas). Todo lo que use el grado va
   con las 59 identificadas.
3. **IDRiD correct (33) solo exploratorio** por n y porque no hay grados 0–1.
4. Las conclusiones se basan en **EPG/Dice** (ranking estable); PG y ROAD se
   reportan como secundarias.

### 4.5 Figuras

En `checkpoints/dat_tiny_512/xai_v2/figs/` (PNG y PDF), regeneradas el 2026-12-17 con
`scripts/fig_xai_x0bis.py`. Las anteriores están en `figs/etiquetas_incorrectas/` y no
deben usarse. La de *oracle* tenía además otro error: en el panel RD≥1, las barras
"target=predicho" eran las de las 81 fotos.
- `x0_bis_subsets.png`
- `x0_bis_per_grade.png`
- `x0_bis_oracle.png`

### 4.6 X2 — Perturbación causal de lesiones

Se borraron/inpaintaron lesiones GT y una región random del mismo tamaño, y se
midió ΔP de la clase predicha y de P(referible). Reporte: `x2_causal_report.json`.

| Dataset | Condición | n | ΔP predicha | ΔP referible | Grade flip |
|---|---|---:|---:|---:|---:|
| IDRiD | ALL | 81 | **+0.286** | +0.185 | 67.9% |
| IDRiD | MA | 81 | +0.012 | +0.010 | 6.2% |
| IDRiD | HE | 80 | +0.081 | +0.037 | 20.0% |
| IDRiD | EX | 81 | +0.066 | +0.038 | 19.8% |
| IDRiD | SE | 40 | +0.027 | +0.002 | 15.0% |
| IDRiD | random | 81 | **+0.009** | +0.001 | 4.9% |
| DDR | ALL | 225 | **+0.078** | +0.118 | 28.4% |
| DDR | MA | 124 | +0.013 | +0.030 | 8.1% |
| DDR | HE | 194 | +0.019 | +0.051 | 16.0% |
| DDR | EX | 171 | +0.022 | +0.027 | 9.9% |
| DDR | SE | 42 | +0.013 | +0.018 | 2.4% |
| DDR | random | 225 | **+0.001** | +0.001 | 1.3% |

La tabla no usa el grado. Con las 59 fotos: ALL +0.267, MA +0.010, HE +0.068, EX
+0.059, SE +0.022 y random +0.006 (cambio de grado 64.4% vs 3.4%).

Correlación entre energía Deform-CAM (ALL) y ΔP:

| Dataset | Subset | n | Spearman | AUC (ΔP>0.05) |
|---|---|---:|---:|---:|
| IDRiD | all | 81 | 0.187 | 0.707 |
| IDRiD (59) | all | 59 | 0.148 [−0.130,0.406] | 0.642 |
| IDRiD (59) | correct | 33 | 0.115 [−0.256,0.491] | 0.545 |
| DDR | all | 225 | 0.185 | 0.634 |
| DDR | correct | 139 | −0.024 | 0.562 |

**Lectura**: el modelo **sí usa las lesiones**; borrarlas baja P mucho más que
borrar una región random. **No hay evidencia de que la energía de Deform-CAM en
las lesiones prediga cuánto pesan en la decisión**: en IDRiD la correlación es débil
y su IC incluye el cero, y en DDR es baja (0.185) y nula en correctos. El 0.502
publicado antes para IDRiD correct (n=23) salía de las etiquetas: con las mismas 59
fotos y las etiquetas viejas da 0.451. Remover MA sola casi no cambia la decisión,
consistente con su baja representación/energía.

### 4.7 X3 — Consistencia explicación–segmentación

Se corrió EffNet A2_val full-res y se comparó el top-10% de Deform-CAM con la
máscara predicha y la GT. IDRiD se evaluó solo en las 27 imágenes de test
(las 54 de train no están en `seg_fullres/idrid/test`). Reporte:
`x3_consistency_report.json`.

| Dataset | n | Dice top10 vs pred | Energy vs pred | Dice top10 vs GT | Energy vs GT | Dice seg vs GT |
|---|---:|---:|---:|---:|---:|---:|
| IDRiD | 27 | 0.109 | 0.081 | 0.194 | 0.175 | 0.083 |
| DDR | 225 | 0.040 | 0.040 | 0.084 | 0.103 | 0.133 |

**Lectura**: la concordancia es baja. El segmentador A2_val tiene Dice bajo en
estos cortes (IDRiD test 0.083; DDR 0.133) y Deform-CAM no es un sustituto de
segmentación. La consistencia no sirve como validación fuerte; se reporta como
evidencia negativa y se prioriza la validación causal (X2).

Con el segmentador final **HR-FPN 384** (`x3_consistency_hrfpn.json`) el Dice
del segmentador sube levemente (IDRiD 0.092; DDR 0.152), pero la concordancia
con Deform-CAM sigue baja (DDR dice_top10_pred 0.032, IDRiD 0.096). La
conclusión no cambia.

## 5. X1 — Deform-CAM v2 (ablación negativa)

### 5.1 Ablación corregida

**IDRiD** (PG/EPG n=81; fidelidad n=50; ROAD n=25):

| Run | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ | PG ↑ |
|---|---:|---:|---:|---:|---:|
| X1-0 density_cam | **0.174** | 0.125 | **0.447** | **0.120** | 0.432 |
| X1-A + gradient | 0.092 | 0.124 | 0.391 | 0.154 | **0.457** |
| X1-B + rollout | 0.088 | **0.122** | 0.388 | 0.154 | 0.395 |
| X1-C + offset | 0.041 | 0.151 | 0.371 | 0.194 | 0.000 |
| X1-C full (A+B+C) | 0.080 | 0.127 | 0.390 | 0.158 | 0.012 |

Control con las 59 fotos y la muestra de fidelidad corregida: mismas conclusiones.

| Run | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ | PG ↑ |
|---|---:|---:|---:|---:|---:|
| X1-0 density_cam | **0.165** | 0.132 | **0.431** | **0.131** | 0.390 |
| X1-A + gradient | 0.088 | 0.119 | 0.373 | 0.159 | **0.458** |
| X1-B + rollout | 0.084 | **0.118** | 0.369 | 0.159 | 0.390 |
| X1-C + offset | 0.040 | 0.148 | 0.355 | 0.200 | 0.000 |
| X1-C full (A+B+C) | 0.077 | 0.124 | 0.372 | 0.166 | 0.000 |

**DDR** (PG/EPG n=225; fidelidad n=50; ROAD n=25):

| Run | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ | PG ↑ |
|---|---:|---:|---:|---:|---:|
| X1-0 density_cam | **0.103** | **0.191** | **0.452** | **0.206** | 0.280 |
| X1-A + gradient | 0.055 | 0.211 | 0.364 | 0.241 | **0.311** |
| X1-B + rollout | 0.051 | 0.212 | 0.363 | 0.242 | 0.302 |
| X1-C + offset | 0.022 | 0.234 | 0.361 | 0.281 | 0.000 |
| X1-C full (A+B+C) | 0.043 | 0.214 | 0.366 | 0.247 | 0.036 |

Sanity (10 imágenes, seed 42): x1_0 0.046; x1_a −0.018; x1_b −0.019;
x1_c 0.060; x1_c_full −0.012. Estabilidad flip H: 0.779 / 0.559 / 0.549 /
0.480 / 0.540.

### 5.2 DAS (offset field)

| Dataset | DAS_energy | Chance | DAS/chance | DAS_ratio | DAS_MA | MA/chance |
|---|---:|---:|---:|---:|---:|---:|
| IDRiD | 0.041 | 0.026 | 2.70 | 2.79 | 0.0014 | 1.42 |
| DDR | 0.022 | 0.011 | 5.44 | 5.54 | 0.0008 | 3.98 |

El campo de offsets se concentra en lesiones grandes (2.7×/5.4× azar), pero en
MA apenas supera el azar en IDRiD (1.42×). Es evidencia complementaria, no un
mapa localizador.

### 5.3 Gate y decisión

**FAIL 0/4** en ambos datasets para `x1_c_full` vs `x1_0`; PG drop 0.420 IDRiD y
0.244 DDR. Con las 59 fotos de IDRiD el gate también falla 0/4 (PG drop 0.390).
X1-A mejora PG (+0.025/+0.031) pero hunde EPG, insertion y ROAD.
El CAM clase-discriminativo es esencial; el rollout no aporta; el offset solo no
localiza. **Se conserva `density_cam`**; D/E/F no se ejecutan.

### 5.4 Figuras

- `x1_ablation.png`
- `x1_das.png`

## 6. Conclusiones

1. `density_cam` es una explicación nativa, barata y con **EPG superior** a
   Grad-CAM++/HiResCAM e IG de forma robusta (ranking EPG perfectamente estable).
2. IG gana PG, deletion e insertion; Grad-CAM++/HiResCAM ganan insertion. No hay
   ganador único: hay que reportar varios ejes.
3. `density_cam` pasa sanity checks; Grad-CAM++/HiResCAM se parecen más al modelo
   random, una señal de menor especificidad al modelo.
4. En IDRiD el clasificador tiene un desempeño moderado (accuracy 0.559, QWK 0.472
   en 59 fotos de grado 2–4), con sesgo hacia el grado 3. El colapso publicado antes
   (QWK −0.045) era un error de etiquetas. DDR sigue siendo el benchmark primario de
   fidelidad a la decisión por tamaño de muestra.
5. MA sigue siendo la debilidad principal de Deform-CAM; X1 no la resolvió.
6. X2 muestra que el modelo usa las lesiones (ΔP ALL >> random). No muestra que la
   energía de Deform-CAM anticipe ese efecto, ni en IDRiD ni en DDR.
7. X3 muestra baja concordancia con el segmentador; Deform-CAM no reemplaza una
   máscara y el segmentador actual tiene Dice bajo en estos cortes.

## 7. Limitaciones y resultados negativos

- Las etiquetas de IDRiD estuvieron mal dos veces (Enmiendas 4 y 5). Ningún número
  anterior que dependa del grado en IDRiD debe citarse.
- 22 de las 81 fotos de IDRiD no tienen un grado confiable (21 sin copia en *Disease
  Grading* y 1 con dos grados).
- Las 59 útiles no incluyen grados 0 ni 1: no dicen nada sobre ojos sanos o leves.
- IDRiD correct (33) es chico; solo exploratorio.
- ROAD es una aproximación (`inpaint` Telea + ruido), no la implementación oficial.
- El subset de fidelidad DDR es uniforme, no estratificado; su distribución es
  1:4, 2:39, 3:1, 4:6.
- Coverage@10% favorece mapas amplios; no es primaria.
- X1-A/B/C es una ablación negativa; no prueba que “todo Deform-CAM v2” falle,
  solo las variantes probadas.
- No se hizo estudio humano.

## 8. Reproducibilidad

Los comandos escriben por defecto en `xai_v2/` y pisarían los reportes publicados: usar
otro `--out` al repetirlos. X0-bis, DAS y el gate tienen esa ruta fija o por defecto.

```bash
# Labels IDRiD (Enmienda 5): cruce por contenido y CSV con las 81 fotos, 59 con grado
python scripts/match_idrid_labels.py --out docs/registro/idrid_etiquetas_por_contenido.csv
python scripts/prepare_idrid.py --labels-only

# X0 métricas (maps ya cacheados)
python scripts/eval_xai_faithfulness.py --stage metrics \
  --out checkpoints/dat_tiny_512/xai_v2 --datasets idrid,ddr \
  --methods density,density_cam,gradcam++,hirescam,ig,random,center \
  --steps 25 --road-images 50 --road-steps 25 --bootstrap 2000 \
  --stability-images 20 --sanity-images 20 --faith-per-dataset 50 \
  --fidelity-methods density,density_cam,gradcam++,hirescam,ig

# X1 métricas (maps ya cacheados)
python scripts/eval_xai_v2.py --stage metrics \
  --out checkpoints/dat_tiny_512/xai_v2 \
  --variants x1_0,x1_a,x1_b,x1_c,x1_c_full \
  --steps 25 --road-images 50 --road-steps 25 --bootstrap 2000 \
  --stability-images 10 --sanity-images 10 --faith-per-dataset 50

# X0-bis
python scripts/eval_xai_validity.py
python scripts/eval_xai_das.py
python scripts/eval_xai_gate.py

# Oracle target=GT
python scripts/eval_xai_oracle.py --overwrite

# Recálculo de IDRiD solo con las 59 fotos, en carpeta aparte, y figuras de X0-bis
python scripts/recalc_xai_idrid.py
python scripts/compare_xai_idrid.py
python scripts/fig_xai_x0bis.py
```
