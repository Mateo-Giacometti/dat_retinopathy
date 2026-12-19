# Bitácora de segmentación v2

Registro cronológico para la tesis: qué se hizo, por qué, con qué evidencia y
qué se decidió, incluidos los resultados negativos. Trabajo de validación
técnica retrospectiva; no demuestra utilidad clínica.

**Regla de uso**: cada experimento se escribe acá *antes* de correrlo (hipótesis,
cambio único, criterio de decisión) y se completa después con el resultado, sea
cual sea. Los números salen de archivos del repo o de `checkpoints/`, citados en
cada tabla.

## 1. Por qué una v2 (2026-12-16)

Una auditoría del código encontró defectos que afectan a todos los números de
segmentación anteriores (v1, incluido el mDice test 0.5059).

| # | Defecto en v1 | Efecto medido | Evidencia | Corrección en v2 |
|---|---|---|---|---|
| D1 | El recorte usa `y, x, w, h` en vez de `x, y, w, h` (`prepare_seg_data.py`) | DDR pierde en promedio 8.4% de la retina (máx. 37.6%; 164 de 383 imágenes pierden más de 5%). IDRiD: 3.6% (máx. 8.3%). TJDR-UWF: no afectado | `docs/registro/auditoria_seg_v1.json` | `crop_fov` |
| D2 | El recorte se agranda mirando la máscara de referencia | 181 de 383 imágenes DDR y 48 de 54 IDRiD. En test sería información que no existe en uso real | ídem | El recorte usa solo la imagen; ninguna lesión de train/val queda fuera (`docs/registro/seg_v2_recorte.csv`) |
| D3 | La validación de cada época predice solo las 4 esquinas y compara con la imagen completa | No predecir nada puntúa 0.382; una predicción perfecta, 0.398 / 0.434 / 0.487 (parches 256 / 384 / 512). La elección de época apenas dependía de la calidad del modelo | ídem | Ventana deslizante sobre la imagen completa |
| D4 | Los umbrales se ajustan con una regla (`p_c >= t`) y se aplican con otra (clase más probable + umbral) | Umbrales bajos, como MA 0.05, no tienen efecto al evaluar | `tune_seg_thresholds.py` y `eval_segmenter.py` | Una sola regla, `p_c >= t_c`, en todo el flujo |
| D5 | El Dice por imagen vale 1 si la lesión no está y no se predice | Infla las lesiones poco frecuentes, sobre todo SE | `eval_segmenter.py::dice_iou_aupr` | Dice agrupado, Dice solo en imágenes con la lesión y falsas alarmas por separado |
| D6 | Fotos del mismo ojo en particiones distintas | 6 imágenes de val y 1 de test tenían en train otra foto del mismo ojo | `docs/registro/seg_duplicados.csv` | 11 imágenes excluidas de train; val y test no cambian |
| D7 | El muestreo de fondo nunca alcanza la última media ventana inferior y derecha; `seed`, `lesion_prob`, `focal_gamma` y `warmup_epochs` del YAML no se usaban | No medido | `patch_dataset.py`, `train_segmenter.py` | Muestreo uniforme; todo parámetro del YAML se usa |
| D8 | Sin reanudación ni registro de entorno | Corridas perdidas por cortes | `HANDOVER.md` §4 | `last.pt` por época, `manifest.jsonl`, `metrics.csv` |

Los archivos v1 se conservan sin cambios de comportamiento para poder reproducir
los resultados históricos.

### Detección de fotos del mismo ojo (D6)

Se compararon todos los pares de DDR + IDRiD + TJDR-UWF con SIFT + RANSAC
(`scripts/audit_seg_duplicates.py`). Se consideró mismo ojo a partir de 12
correspondencias coherentes: los pares de DDR e IDRiD por encima del corte tienen
45 o más y los que quedan por debajo, 9 o menos. Se miraron cuatro pares a ojo.
Limitación: no detecta el otro ojo del mismo paciente, porque los
datasets no publican el identificador de paciente.

## 2. Protocolo v2 (fijado antes de ver resultados)

- **Datos**: DDR + IDRiD + TJDR-UWF. Train 570 (324 + 46 + 200), val 102
  (57 + 8 + 37). Listas en `configs/splits/`.
- **Test**: DDR 225 + IDRiD 27. No se procesó ni se evaluó en v2. Se usará una
  vez, con el modelo y los umbrales ya elegidos. El test ya fue consultado muchas
  veces en v1, así que no es un conjunto intacto; debe declararse en la tesis.
- **Métrica primaria**: AUPR agrupada, promedio de las 4 lesiones, en val DDR +
  IDRiD (65 imágenes, el mismo dominio que el test). No depende de umbrales y es
  la métrica oficial del desafío IDRiD.
- **Secundarias**: Dice agrupado con umbral elegido por validación cruzada, Dice
  en imágenes con la lesión, falsas alarmas en imágenes sin ella, y sensibilidad y
  falsos positivos por lesión. TJDR-UWF se informa aparte.
- **Comparación de variantes**: un cambio por vez contra la referencia, misma
  semilla, diferencia con IC 95% por bootstrap pareado de imágenes (1000
  réplicas). Se adopta si la AUPR media sube y el IC no incluye el 0; si lo
  incluye, se informa como no concluyente. La variante final se repite con 3
  semillas.
- **Reproducibilidad**: la semilla fija el muestreo y los aumentos, pero la GPU
  no es determinista bit a bit: dos corridas cortas iguales dieron 0.4487 y 0.4491
  de pérdida en la primera época.

## 3. Análisis previos a entrenar (solo validación)

Con el modelo v1 `seg_hrfpn_512` sobre val:

- **MA, sobre 102 imágenes** (mapas en `checkpoints/ma_stage2/cache/val`): con umbral 0.05
  se detecta el 43.7% de las lesiones con 3.8 falsos positivos por imagen; el
  Dice dentro de las detectadas es 0.71. El problema principal es la falta de
  detección, no el contorno.
- **Tamaño**: diámetro mediano por imagen de los MA, 8.1 px en DDR y 17.8 px en IDRiD. El
  entrenamiento no tiene variación de escala.
- **Negativo, agrandar sin reentrenar**: llevar 17 imágenes DDR a 3500 px de
  ancho empeora MA (Dice 0.248 → 0.135; diferencia −0.109, IC 95% −0.173 a
  −0.072). No responde si ayudaría reentrenando a esa escala.

Estos tres análisis se hicieron con scripts temporales y con los recortes v1;
antes de citarlos en la tesis hay que repetirlos sobre v2.

## 4. Experimentos

| ID | Cambio único | Hipótesis | Estado |
|---|---|---|---|
| P0 | Modelo v1 `seg_hrfpn_512` medido con la métrica v2 | Puente entre números v1 y v2 | Completo (2026-12-16) |
| R0 | Referencia v2 (`configs/seg_v2_ref.yaml`): misma arquitectura y pérdida, base corregida, desde ImageNet | Nueva línea de base; puede dar menos que v1 | Completo (2026-12-16). Media sin diferencia concluyente con P0 |
| R1 | R0 con 20 épocas completas y promedio móvil de pesos (`configs/seg_v2_r1.yaml`) | Reduce el ruido entre épocas, que en R0 es del tamaño de las mejoras buscadas | Completo en 3 semillas (2026-12-17). Nueva referencia |
| L1 | R1 + Dice de la pérdida solo en las clases presentes en cada parche (`configs/seg_v2_l1.yaml`) | Hoy, si la lesión no está en el parche, marcar pocos píxeles cuesta casi el máximo; eso frenaría la detección | Completo (2026-12-16). No concluyente en AUPR; no se adopta |
| E1 | R1 + variación de escala al entrenar (`configs/seg_v2_e1.yaml`) | El modelo es sensible al tamaño y DDR e IDRiD difieren 2.2 veces | Completo (2026-12-17). Negativo: empeora MA; no se adopta |
| E2 | R1 + retina llevada a un lado común de 2048 px, también al predecir (`configs/seg_v2_e2.yaml`) | Iguala el tamaño de las lesiones entre datasets, en vez de pedirle al modelo que tolere la diferencia | Completo en 3 semillas (2026-12-17). No concluyente; no se adopta, la base sigue siendo R1 |

### P0 — Modelo v1 con la métrica v2

Checkpoint `checkpoints/seg_hrfpn_512/best.pt`, val v2 DDR + IDRiD (65 imágenes),
ventana 512 con paso 256 y TTA de espejos. Fuente:
`checkpoints/seg_v2_puente_hrfpn512_viejo/eval_val.json`.

| Métrica | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| AUPR agrupada | 0.310 | 0.412 | 0.801 | 0.654 | **0.544** (IC 95% 0.446–0.611) |
| Dice agrupado (umbral por CV) | 0.389 | 0.402 | 0.743 | 0.648 | 0.546 |
| Dice en imágenes con la lesión | 0.416 | 0.393 | 0.583 | 0.572 | 0.491 |
| Sensibilidad por lesión | 0.420 | 0.301 | 0.569 | 0.330 | 0.405 |
| Falsos positivos por imagen | 3.8 | 5.6 | 4.0 | 1.8 | 3.8 |
| Falsa alarma en imágenes sin la lesión | 0.667 | 0.286 | 0.263 | 0.143 | 0.340 |

Lectura: MA es la lesión con menor AUPR, seguida por HE, y en ambas se pierde más
de la mitad de las lesiones. En TJDR-UWF la AUPR media es 0.316. No son números de
test ni se comparan con el 0.5059. Además, este modelo eligió época y
umbrales con estas mismas imágenes de val, y una de ellas tenía en su train otra
foto del mismo ojo: puede ser algo optimista.

### R0 — Referencia v2

Comando: `python scripts/train_seg_v2.py --config configs/seg_v2_ref.yaml`.
Registro por época en `checkpoints/seg_v2_ref_s42/metrics.csv`; entorno y versión
del código en `manifest.jsonl`.

Diferencias con v1 además de los defectos corregidos: parte de ImageNet y no de
`seg_abl_A2_val`, porque ese modelo se entrenó con el recorte defectuoso. Por eso
R0 − P0 mide el paquete completo de correcciones, no cada una por separado.

**Resultado.** Cortó en la época 13; la mejor fue la 5. Mismas condiciones de
evaluación que P0. Fuentes: `checkpoints/seg_v2_ref_s42/eval_val.json` y
`docs/registro/R0_vs_P0.json`.

| | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| AUPR P0 (v1) | 0.310 | 0.412 | 0.801 | 0.654 | 0.544 |
| AUPR R0 | 0.305 | 0.625 | 0.788 | 0.481 | **0.550** |
| Diferencia | −0.005 | +0.214 | −0.013 | −0.173 | +0.006 |
| IC 95% | −0.058 a 0.034 | 0.083 a 0.338 | −0.052 a 0.012 | −0.290 a −0.076 | −0.050 a 0.047 |
| Dice agrupado (CV) R0 | 0.363 | 0.606 | 0.715 | 0.467 | 0.538 |
| Sensibilidad por lesión R0 | 0.391 | 0.496 | 0.531 | 0.254 | 0.418 |

**Lectura.** Corregir la base no cambió la media de forma concluyente. HE sube y
SE baja, pero no se puede atribuir a las correcciones: dentro de la misma corrida
la AUPR de SE varió entre 0.33 y 0.59 desde la época 3, y la media entre 0.46 y 0.53. El IC por
bootstrap solo mide el azar de las imágenes, no el del entrenamiento.

### Enmienda 1 al protocolo (2026-12-16, después de R0 y antes de R1)

- Se agrega R1, que no estaba planeado. Motivo: R0 cortó con la tasa de
  aprendizaje todavía alta y con una variación entre épocas tan grande como las
  mejoras que se buscan.
- R1 y las variantes siguientes corren 20 épocas completas, sin corte anticipado.
  Se evalúa el promedio móvil de los pesos (0.999) y se sigue eligiendo la época
  por AUPR media en val.
- El IC por bootstrap con una sola semilla pasa a ser un filtro, no una decisión:
  ninguna variante se adopta sin repetirla, junto con su referencia, en 3 semillas.
- L1 se compara contra R1 con cualquier resultado de R1. Se mira también la
  sensibilidad por lesión y las falsas alarmas, porque la hipótesis es que sube la
  detección a costa de más falsas alarmas.

### R1 — Entrenamiento estable

20 épocas completas; la mejor fue la 10. Fuentes: `checkpoints/seg_v2_r1_s42/`
(`metrics.csv`, `eval_val.json`), `docs/registro/R1_vs_R0.json` y `R1_vs_P0.json`.

| | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| AUPR R1 | 0.346 | 0.603 | 0.790 | 0.583 | **0.580** (IC 95% 0.494–0.628) |
| Diferencia con R0 | +0.041 | −0.022 | +0.002 | +0.102 | +0.031 |
| IC 95% | 0.019 a 0.072 | −0.057 a 0.029 | −0.015 a 0.044 | 0.017 a 0.197 | 0.002 a 0.070 |
| Dice agrupado (CV) | 0.416 | 0.607 | 0.716 | 0.533 | 0.568 |
| Sensibilidad por lesión | 0.448 | 0.583 | 0.597 | 0.258 | 0.472 |
| Falsos positivos por imagen | 4.2 | 9.4 | 5.4 | 0.8 | 4.9 |
| Falsa alarma en imágenes sin la lesión | 0.889 | 0.571 | 0.263 | 0.095 | 0.455 |

**Lectura.** Pasa el filtro contra R0, con el límite inferior del IC apenas sobre
cero y una sola semilla: falta confirmarlo. Contra el modelo v1 la media sube
+0.036, no concluyente (IC 95% −0.011 a 0.079). La curva es mucho más suave que
la de R0. MA mejora hasta la época 11 y se mantiene, pero HE baja de 0.55 (época
5) a 0.45 (época 20) mientras la pérdida de entrenamiento sigue bajando: es
compatible con sobreajuste.

**Repetición con 3 semillas (2026-12-17).** Fuentes: `eval_val.json` de
`seg_v2_r1_s{42,43,44}`, `docs/registro/R1x3_vs_R0.json` y `R1x3_vs_P0.json`
(`scripts/compare_seeds_seg_v2.py`: promedia la AUPR de las semillas y remuestrea
imágenes).

| AUPR | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| Semilla 42 | 0.346 | 0.603 | 0.790 | 0.583 | 0.580 |
| Semilla 43 | 0.347 | 0.611 | 0.805 | 0.619 | 0.595 |
| Semilla 44 | 0.315 | 0.578 | 0.808 | 0.569 | 0.567 |
| **Promedio ± desvío** | 0.336 ± 0.018 | 0.597 ± 0.018 | 0.801 ± 0.010 | 0.590 ± 0.026 | **0.581 ± 0.014** |
| Promedio − P0 (v1) | +0.026 | +0.186 | +0.000 | −0.063 | +0.037 |
| IC 95% | −0.011 a 0.054 | 0.049 a 0.310 | −0.021 a 0.048 | −0.131 a −0.005 | 0.001 a 0.075 |
| Promedio − R0 | +0.031 | −0.028 | +0.013 | +0.109 | +0.031 |
| IC 95% | 0.008 a 0.064 | −0.055 a 0.018 | −0.005 a 0.062 | 0.036 a 0.199 | 0.006 a 0.073 |

**Lectura.** Las tres semillas quedan por encima de R0 y del modelo v1 en la media.
La ventaja sobre v1 viene de HE; SE es peor que en v1. Límites: R0 y v1 tienen una
sola corrida, la época se elige con las mismas imágenes de val con que se informa, y
el límite inferior contra v1 está pegado a cero. Solo por cambiar la semilla, la
media se mueve hasta 0.028: una variante con una semilla y una diferencia menor que
eso no se distingue del azar. En las tres semillas la mejor época es la 10 u 11 y
después la media baja entre 0.03 y 0.05, sobre todo por SE y HE: hay sobreajuste.

### L1 — Dice solo en las clases presentes

20 épocas completas; la mejor fue la 6. Fuentes: `checkpoints/seg_v2_l1_s42/` y
`docs/registro/L1_vs_R1.json`.

| | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| AUPR L1 | 0.353 | 0.620 | 0.782 | 0.618 | **0.593** (IC 95% 0.499–0.645) |
| Diferencia con R1 | +0.007 | +0.017 | −0.008 | +0.035 | +0.013 |
| IC 95% | −0.021 a 0.029 | −0.052 a 0.063 | −0.043 a 0.017 | −0.030 a 0.112 | −0.013 a 0.035 |
| Dice agrupado (CV) | 0.411 | 0.599 | 0.704 | 0.549 | 0.566 |
| Sensibilidad por lesión | 0.587 | 0.548 | 0.663 | 0.325 | 0.531 |
| Falsos positivos por imagen | 11.6 | 8.3 | 13.7 | 2.5 | 9.0 |
| Falsa alarma en imágenes sin la lesión | 1.000 | 0.929 | 0.947 | 0.357 | 0.808 |

**Lectura.** La AUPR media no cambia de forma concluyente y el Dice es igual. Cada
modelo usa su propio umbral: L1 detecta más lesiones, pero con casi el doble de
falsos positivos por imagen y falsas alarmas en el 81% de los casos sin la lesión
(R1: 45%). En TJDR-UWF la AUPR media baja de 0.380 a 0.322 (sin IC). A favor de L1:
su AUPR media en val fue mayor que la de R1 en las 20 épocas, pero es una sola semilla.

**A igual cantidad de falsos positivos** (análisis agregado después de ver los
resultados, ver Enmienda 2; `docs/registro/froc_vs_R1.json`). Sensibilidad por
lesión, media de las 4:

| Falsos positivos por imagen | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| R1 | 0.285 | 0.377 | 0.466 | 0.569 |
| L1 | 0.259 | 0.344 | 0.423 | 0.525 |
| Diferencia | −0.026 | −0.033 | −0.043 | −0.044 |
| IC 95% | −0.052 a 0.001 | −0.053 a −0.007 | −0.084 a −0.009 | −0.084 a 0.013 |

La hipótesis no se sostiene: la mayor detección de L1 viene de aceptar más falsos
positivos. En EX detecta menos que R1 en los cuatro niveles (−0.08 a −0.09, todos
los IC por debajo de 0). En MA la diferencia no es concluyente en ningún nivel.
Nota: una primera versión de este análisis usaba umbrales solo hasta logit 8 y
daba 0 para MA de L1 con 1 falso positivo; era un error de la grilla y se corrigió.
Segunda corrección (2026-12-17): los umbrales empezaban en logit −8 y en MA y SE la
curva de R1 no llega a 8 falsos positivos (máximo 5.5 y 4.5), así que ese nivel
subestimaba a R1. Se amplió la grilla a −16; la tabla ya tiene los valores corregidos.

**Decisión: L1 no se adopta**; las variantes siguientes parten de R1.

### E1 — Variación de escala al entrenar (escrito antes de correrlo)

- **Cambio único sobre R1**: la mitad de los parches se recorta de una ventana más
  grande o más chica y se lleva a 512, con zoom log-uniforme entre 0.5 y 2. Ese
  rango cubre casi toda la diferencia de 2.2 veces entre DDR e IDRiD. La otra mitad
  queda en la escala original, que es la que se usa al predecir. No se ajusta el rango.
- **Hipótesis**: sube MA, la lesión más sensible al tamaño, y baja el sobreajuste de HE.
- **Criterio**: el del protocolo, contra R1 con semilla 42.
- **Control**: sin la opción activada, el muestreo da parches idénticos a los del
  código con que corrió R1 (120 parches, mismo hash).

**Resultado (2026-12-17): negativo.** 20 épocas; la mejor fue la 9. Fuentes:
`checkpoints/seg_v2_e1_s42/`, `docs/registro/E1_vs_R1.json` y `E1_vs_R1x3.json`.

| | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| AUPR E1 | 0.306 | 0.615 | 0.797 | 0.531 | **0.562** (IC 95% 0.460–0.624) |
| Diferencia con R1, semilla 42 | −0.040 | +0.012 | +0.007 | −0.052 | −0.018 |
| IC 95% | −0.066 a −0.006 | −0.027 a 0.046 | −0.016 a 0.026 | −0.141 a 0.007 | −0.046 a 0.005 |
| Diferencia con el promedio de R1 | −0.030 | +0.018 | −0.004 | −0.059 | −0.019 |
| Dice agrupado (CV) | 0.372 | 0.605 | 0.728 | 0.529 | 0.558 |
| Sensibilidad por lesión | 0.478 | 0.523 | 0.584 | 0.225 | 0.453 |
| Falsos positivos por imagen | 7.1 | 7.0 | 5.6 | 0.8 | 5.2 |

A igual cantidad de falsos positivos tampoco detecta más: sensibilidad media 0.268
contra 0.285 con 1 por imagen (IC 95% de la diferencia −0.043 a 0.011) y 0.345
contra 0.377 con 2 (−0.050 a 0.002). Con 4 y 8 la diferencia es −0.03, no concluyente.

**Lectura.** La hipótesis principal falla: MA empeora en vez de mejorar, y la media
queda por debajo de las tres semillas de R1. La secundaria se cumple a medias: HE ya
no decae (0.58 en la época 20 contra 0.45 en R1), pero SE se derrumba a 0.25.
**Decisión: E1 no se adopta.** Posible explicación, no probada: al achicar los
parches, un MA de 8 px queda en 4 px y deja de ser reconocible.

### E2 — Lado común de retina (escrito antes de correrlo)

Medición previa (`docs/registro/seg_v2_tamano_lesiones.csv`, train + val, sobre las
máscaras): diámetro mediano de los MA, en píxeles.

| | DDR | IDRiD | TJDR-UWF |
|---|---:|---:|---:|
| Lado mediano de la retina | 1724 | 3548 | 3912 |
| MA, resolución original | 8.4 | 17.6 | 14.4 |
| MA con lado 2048 | 9.3 | 10.2 | 7.5 |

Llevar las retinas al mismo lado casi elimina la diferencia entre DDR e IDRiD, y lo
mismo pasa con HE y EX.

- **Cambio único sobre R1**: cada retina recortada se lleva a 2048 px de lado mayor,
  al entrenar y al predecir. Sin la variación de escala de E1. Las métricas se
  calculan siempre en la resolución original: las probabilidades se reescalan antes
  de comparar con la máscara.
- **Por qué 2048**: es el valor redondo más cercano a DDR, que es la mayor parte de
  val y test, así se interpola poco. No se ajusta.
- **Efecto que viene incluido**: en IDRiD y TJDR-UWF cada parche de 512 abarca casi el
  doble de ancho de retina, así que el modelo ve más contexto y más superficie por época.
- **Hipótesis**: sube MA en DDR. Riesgo: en IDRiD las lesiones se achican y podría
  perder detalle.
- **Criterio**: contra R1 con semilla 42 y contra el promedio de las 3 semillas; se
  informa también por dataset.
- **Control**: con la opción apagada los parches son idénticos a los de R1 (mismo
  hash); 11 pruebas automáticas en verde.

**Resultado con semilla 42 (2026-12-17).** 20 épocas; la mejor fue la 9. Fuentes:
`checkpoints/seg_v2_e2_s42/`, `docs/registro/E2_vs_R1.json`, `E2_vs_R1x3.json` y
`E2_vs_R1x3_por_dataset.json`.

| | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| AUPR E2 | 0.368 | 0.617 | 0.819 | 0.632 | **0.609** (IC 95% 0.517–0.658) |
| Diferencia con R1, semilla 42 | +0.023 | +0.014 | +0.029 | +0.049 | +0.028 |
| IC 95% | −0.000 a 0.046 | −0.028 a 0.075 | 0.003 a 0.054 | −0.042 a 0.093 | 0.000 a 0.049 |
| Diferencia con el promedio de R1 | +0.033 | +0.020 | +0.018 | +0.041 | +0.028 |
| IC 95% | 0.012 a 0.050 | −0.023 a 0.081 | −0.005 a 0.033 | −0.056 a 0.085 | −0.005 a 0.047 |
| Dice agrupado (CV) | 0.423 | 0.623 | 0.742 | 0.639 | 0.607 |
| Sensibilidad por lesión | 0.426 | 0.610 | 0.585 | 0.287 | 0.477 |
| Falsos positivos por imagen | 3.5 | 7.6 | 4.6 | 0.6 | 4.1 |

AUPR por dataset contra el promedio de R1 (diferencia e IC 95%):

| | MA | Media de las 4 |
|---|---:|---:|
| DDR (57) | +0.017 (−0.022 a 0.037) | +0.009 (−0.027 a 0.034) |
| IDRiD (8) | +0.034 (0.001 a 0.062) | +0.047 (−0.012 a 0.065) |
| TJDR-UWF (37) | −0.135 (−0.277 a −0.008) | +0.041 (−0.022 a 0.098) |

**Lectura.** Es la media más alta hasta ahora y supera a las tres semillas de R1, pero
el IC toca el 0. La explicación propuesta no queda confirmada: se esperaba que MA
subiera en DDR y ahí la mejora es chica y no concluyente; la mayor parte aparece en
IDRiD, con solo 8 imágenes. En TJDR-UWF, donde los MA quedan en 7.5 px, MA empeora
con claridad: no es una mejora general para esa modalidad.

A igual cantidad de falsos positivos (`docs/registro/froc_vs_R1.json`), sensibilidad
media contra R1 con semilla 42:

| Falsos positivos por imagen | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| E2 | 0.303 | 0.401 | 0.494 | 0.594 |
| Diferencia con R1 | +0.018 | +0.024 | +0.027 | +0.025 |
| IC 95% | −0.012 a 0.054 | −0.006 a 0.059 | −0.019 a 0.075 | −0.034 a 0.096 |

La media sube en los cuatro niveles sin ser concluyente. HE mejora con 4 y 8. **MA no
cambia** (entre −0.014 y +0.007): E2 separa mejor los píxeles de MA, pero no encuentra más MA.

**Decisión:** se repite con las semillas 43 y 44. Se adopta solo si el promedio de las
3 semillas supera al de R1 con IC 95% por encima de 0; si no, queda como no
concluyente y la base sigue siendo R1.

**Incidente (2026-12-17, 08:20).** La semilla 43 se cortó en la época 19 porque una prueba
en CPU de otro script agotó la RAM. Se retomó desde el último punto de control; la
reanudación no es idéntica bit a bit a una corrida sin cortes. La época elegida (6) es
anterior al corte, así que no cambia el modelo evaluado.

**Resultado con 3 semillas (2026-12-17): no concluyente.** Mejores épocas: 9, 6 y 12.
Fuentes: `eval_val.json` de `seg_v2_e2_s{42,43,44}`, `docs/registro/E2x3_vs_R1x3.json` y
`E2x3_vs_P0.json`.

| AUPR | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| Semilla 42 | 0.368 | 0.617 | 0.819 | 0.632 | 0.609 |
| Semilla 43 | 0.349 | 0.553 | 0.818 | 0.596 | 0.579 |
| Semilla 44 | 0.362 | 0.617 | 0.839 | 0.673 | 0.623 |
| **Promedio ± desvío** | 0.360 ± 0.010 | 0.596 ± 0.037 | 0.825 ± 0.012 | 0.633 ± 0.038 | **0.603 ± 0.022** |
| Promedio de R1 | 0.336 | 0.597 | 0.801 | 0.590 | 0.581 |
| Diferencia | +0.024 | −0.002 | +0.024 | +0.043 | **+0.022** |
| IC 95% | 0.004 a 0.043 | −0.086 a 0.081 | −0.001 a 0.036 | −0.048 a 0.079 | **−0.015 a 0.046** |
| Diferencia con P0 (v1) | +0.050 | +0.184 | +0.024 | −0.020 | +0.060 |
| IC 95% | 0.012 a 0.074 | −0.029 a 0.374 | 0.008 a 0.058 | −0.144 a 0.052 | −0.012 a 0.111 |

Por dataset, promedio de E2 menos promedio de R1 (`docs/registro/E2x3_vs_R1x3_*.json`):

| | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| DDR (57) | +0.011 | −0.040 | +0.014 | +0.013 | −0.000 (−0.038 a 0.029) |
| IDRiD (8) | +0.022 | +0.047 | +0.012 | +0.083 | +0.041 (−0.004 a 0.058) |
| TJDR-UWF (37) | −0.125 (−0.260 a −0.005) | +0.127 (0.060 a 0.209) | +0.098 (0.027 a 0.161) | +0.071 | +0.043 (−0.007 a 0.096) |

Promedio de las 3 semillas, con el umbral propio de cada modelo: Dice agrupado (CV) 0.595
contra 0.567 de R1; sensibilidad por lesión 0.457 contra 0.462, con 3.7 falsos positivos
por imagen contra 4.4 (sin IC).

A igual cantidad de falsos positivos (`docs/registro/froc_E2x3_vs_R1x3.json`), sensibilidad
por lesión promediada sobre las 3 semillas; diferencia con R1 e IC 95%:

| Falsos positivos por imagen | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| R1, media | 0.288 | 0.382 | 0.472 | 0.564 |
| E2, media | 0.312 | 0.397 | 0.486 | 0.587 |
| Diferencia, media | +0.024 (−0.008 a 0.046) | +0.015 (−0.007 a 0.037) | +0.014 (−0.009 a 0.046) | +0.022 (−0.009 a 0.052) |
| Diferencia, MA | −0.006 (−0.046 a 0.030) | −0.010 (−0.037 a 0.018) | +0.006 (−0.027 a 0.035) | +0.003 (−0.033 a 0.030) |
| Diferencia, HE | +0.048 (0.004 a 0.096) | +0.038 (0.002 a 0.076) | +0.038 (0.001 a 0.065) | +0.042 (−0.004 a 0.075) |
| Diferencia, EX | +0.004 (−0.047 a 0.038) | −0.022 (−0.053 a 0.023) | −0.002 (−0.043 a 0.025) | −0.001 (−0.035 a 0.027) |
| Diferencia, SE | +0.051 (−0.017 a 0.124) | +0.052 (−0.020 a 0.109) | +0.015 (−0.044 a 0.133) | +0.046 (−0.028 a 0.151) |

La media sube en los cuatro niveles sin ser concluyente. MA no se detecta más. HE mejora
entre 0.04 y 0.05; con 1, 2 y 4 el IC queda apenas por encima de 0, sin corrección por
comparaciones múltiples.

**Lectura.** La media sube pero el IC incluye el 0, y la semilla 43 queda por debajo del
promedio de R1. En DDR, que es casi todo el test, la diferencia es nula: la ventaja
que se veía con la semilla 42 sale de IDRiD, con 8 imágenes. La hipótesis de que MA
subiría en DDR no se confirma. MA es la única lesión con IC por encima de 0 en el
conjunto, pero es una entre cuatro, sin corrección por comparaciones múltiples, y no es
concluyente dentro de DDR ni de IDRiD por separado. En TJDR-UWF hay un intercambio claro: mejoran HE y EX y
empeora MA. El IC no incluye el azar entre semillas, que se informa como desvío.

**Decisión (regla fijada antes de correr las semillas 43 y 44): E2 no se adopta.** No
prueba que no sirva: con 65 imágenes no se distingue una mejora de este tamaño. La base
sigue siendo R1. El test no se usó.

### Enmienda 2 al protocolo (2026-12-16, después de L1 y antes de E1)

- Se agrega la sensibilidad a igual cantidad de falsos positivos (1, 2, 4 y 8 por
  imagen; `scripts/froc_seg_v2.py`) como métrica secundaria. Motivo: en L1 los
  umbrales por Dice dejaron a los modelos en puntos de trabajo no comparables. Se
  decidió viendo los resultados de L1, pero los niveles se fijaron antes de calcularla.
- Las semillas 43 y 44 de R1 se corren ya, y no al final: hacen falta gane quien
  gane, porque R1 es la referencia, y miden cuánto varía el entrenamiento.

### Enmienda 3 al protocolo (2026-12-17, 14:30, después de E2 y antes de ENS y CV)

Motivo: con 65 imágenes de val no se distinguen mejoras de ~0.02, que es el tamaño de las
que aparecen. Se agregan dos experimentos. Ninguno usa el test.

**ENS, promediar modelos ya entrenados (escrito antes de correrlo).** Sin entrenar nada. Se
promedian las probabilidades de las semillas 42, 43 y 44, en val (65 imágenes).
- Comparaciones primarias, con IC 97.5% por ser dos: (a) los 3 R1 juntos contra el promedio
  de los 3 R1 por separado; (b) los 3 R1 más los 3 E2 contra los 3 R1 juntos.
- Control descriptivo de (b): pares R1+E2 contra pares R1+R1, para separar el efecto de
  combinar escalas del de usar más modelos.
- Costo: 3 o 6 veces más tiempo de predicción.

**Resultado de ENS (2026-12-17): positivo en las dos comparaciones.** Fuentes:
`docs/registro/ENS_*.json`; `scripts/ens_seg_v2.py`, `scripts/run_ens_seg_v2.sh`. Control: con
una sola corrida (R1 s42) los histogramas son idénticos a los de su evaluación original.

AUPR en val (65 imágenes):

| | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| R1, promedio de las 3 semillas por separado | 0.336 | 0.597 | 0.801 | 0.590 | 0.581 |
| 3 R1 juntos | 0.352 | 0.620 | 0.812 | 0.621 | 0.601 |
| 3 E2 juntos | 0.378 | 0.629 | 0.835 | 0.656 | 0.624 |
| **3 R1 + 3 E2 juntos** | 0.381 | 0.644 | 0.833 | 0.664 | 0.631 |

Diferencias con IC 97.5%:

| | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| (a) 3 R1 juntos − R1 por separado | +0.017 (0.012 a 0.024) | +0.023 (0.017 a 0.027) | +0.011 (0.008 a 0.018) | +0.031 (0.002 a 0.046) | +0.020 (0.013 a 0.024) |
| (b) 3 R1 + 3 E2 − 3 R1 | +0.029 (0.011 a 0.048) | +0.025 (−0.011 a 0.064) | +0.021 (0.010 a 0.032) | +0.043 (−0.009 a 0.076) | +0.029 (0.009 a 0.046) |
| Control: par R1+E2 − par R1+R1 | +0.023 (0.008 a 0.039) | +0.015 (−0.019 a 0.054) | +0.017 (0.005 a 0.027) | +0.031 (−0.024 a 0.061) | +0.021 (0.001 a 0.037) |
| 6 modelos − R1 por separado | +0.046 (0.027 a 0.066) | +0.047 (0.013 a 0.085) | +0.032 (0.021 a 0.044) | +0.074 (0.018 a 0.103) | +0.050 (0.029 a 0.066) |
| 6 modelos − modelo v1 (P0) | +0.071 (0.031 a 0.102) | +0.233 (0.053 a 0.394) | +0.032 (0.011 a 0.084) | +0.010 (−0.093 a 0.084) | +0.087 (0.028 a 0.135) |

Comparación (b) por dataset, media de las 4 lesiones: DDR +0.018 (−0.001 a 0.032), IDRiD +0.041 (0.011 a 0.065), TJDR-UWF +0.058 (0.026 a 0.106).

**Lectura.** Es la primera mejora concluyente sobre R1. Promediar semillas ya suma en las
cuatro lesiones, y combinar las dos escalas suma además de usar más modelos: con dos modelos en
ambos lados, R1+E2 supera a R1+R1. E2, que como reemplazo de R1 no era concluyente, sí sirve como
complemento. En DDR solo, (b) no es concluyente (el IC toca el 0). El Dice agrupado (CV) pasa de
0.568 en R1 (semilla 42) a 0.608 con el par R1+E2 (semilla 42) y 0.607 con los seis.

Límites: son las mismas 65 imágenes con que se eligieron las épocas de cada modelo; cada
combinación es una sola, así que no hay desvío entre repeticiones; y predecir cuesta 6 veces más
(2 veces con el par). Falta medir si detecta más lesiones a igual cantidad de falsos positivos.
**Decisión:** el promedio R1 + E2 pasa a ser candidato a sistema final. La validación cruzada lo
pone a prueba con 435 imágenes.

**CV, R1 contra E2 con más imágenes (escrito antes de correrlo).**
- Validación cruzada de 5 particiones sobre train + val (672 imágenes; 435 de DDR + IDRiD).
  Las fotos del mismo ojo van a la misma partición, estratificando por dataset. Las 11
  imágenes excluidas por duplicación siguen excluidas.
- R1 y E2 sin cambios, semilla 42, salvo la época: se usa siempre la 10, sin elegirla
  mirando la partición evaluada. Sale de las corridas anteriores (mejores épocas 10, 11 y
  11 en R1; 9, 6 y 12 en E2). La tasa de aprendizaje sigue la curva de 20 épocas.
- Métrica: AUPR agrupada media sobre las 435 imágenes, cada una predicha por un modelo que
  no la vio. Bootstrap pareado por imagen.
- Comparaciones primarias, IC 97.5%: (a) E2 contra R1; (b) promedio de R1 y E2 contra R1.
- **Regla**: si (a) queda por encima de 0, E2 reemplaza a R1 como base; si solo (b) lo hace,
  el promedio es candidato como sistema y R1 sigue como modelo único. Si ninguna, R1.
- Límites fijados de antemano: 65 de las 435 imágenes ya se usaron para formular E2 y
  elegir la época 10, así que se informa también sobre las 370 restantes. En (b) son dos
  modelos contra uno.

**Resultado de CV (2026-12-17, 22:05): E2 reemplaza a R1 como base.** Fuente:
`docs/registro/cv5_seg_v2.json`; `scripts/compare_cv5_seg_v2.py`. Las 10 corridas llegaron a la
época 10; cada partición tiene 135 o 136 imágenes, sin fotos en común con su entrenamiento.

AUPR agrupada sobre las fotos no vistas, DDR + IDRiD (435 imágenes):

| | MA | HE | EX | SE | Media | Dice CV |
|---|---:|---:|---:|---:|---:|---:|
| R1 | 0.326 | 0.461 | 0.722 | 0.514 | 0.505 | 0.521 |
| E2 | 0.364 | 0.545 | 0.729 | 0.604 | 0.560 | 0.556 |
| Promedio R1 + E2 | 0.370 | 0.549 | 0.747 | 0.610 | 0.569 | 0.560 |

Diferencias con IC 97.5% (bootstrap pareado por ojo):

| | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| **(a) E2 − R1** | +0.038 (0.017 a 0.061) | +0.085 (−0.014 a 0.179) | +0.008 (−0.015 a 0.034) | +0.090 (0.027 a 0.160) | **+0.055 (0.022 a 0.086)** |
| **(b) promedio − R1** | +0.044 (0.029 a 0.061) | +0.089 (0.028 a 0.152) | +0.026 (0.013 a 0.042) | +0.096 (0.058 a 0.136) | **+0.064 (0.043 a 0.083)** |

Controles y desgloses (media de las 4 lesiones):

| Subconjunto | n | E2 − R1 | Promedio − R1 |
|---|---:|---:|---:|
| Sin las 65 de la val original | 370 | +0.052 (0.021 a 0.080) | +0.063 (0.044 a 0.081) |
| DDR | 381 | +0.037 (−0.000 a 0.074) | +0.052 (0.029 a 0.074) |
| IDRiD | 54 | +0.077 (0.029 a 0.116) | +0.076 (0.045 a 0.100) |
| TJDR-UWF (no entra en la primaria) | 237 | +0.051 (0.006 a 0.093) | +0.080 (0.053 a 0.106) |

Por partición (AUPR media; descriptivo): R1 0.480 / 0.526 / 0.467 / 0.529 / 0.587; E2 0.600 /
0.513 / 0.501 / 0.589 / 0.617; promedio 0.586 / 0.552 / 0.517 / 0.588 / 0.635. E2 supera a R1 en 4
de 5 particiones y el promedio en las 5.

**Decisión, según la regla fijada: E2 reemplaza a R1 como base de v2.** (a) queda por encima de
0, también sin las 65 imágenes usadas para formular E2. Lo que no cambia sin autorización: el
modelo final de la tesis y el test, que sigue sin usarse. Elegir entre E2 solo y el promedio
R1 + E2 queda para el usuario.

Lectura y límites:
- La ganancia viene sobre todo de SE, MA y HE. EX casi no cambia con E2 solo; el promedio sí la
  mejora un poco.
- El promedio supera a E2 por +0.009 en la media, sin IC: no era una comparación planeada. Por
  dataset: DDR +0.014, IDRiD −0.002, TJDR-UWF +0.030.
- En TJDR-UWF, E2 empeora MA (−0.080, IC −0.155 a −0.000), como ya se vio en val (−0.125). El
  promedio lo corrige (+0.004 frente a R1). Es un argumento a favor del promedio para ese tipo
  de imagen, pero TJDR-UWF no está en la métrica primaria.
- Las AUPR son más bajas que en val (0.505 contra 0.58 en R1). Puede deberse a que cada modelo
  entrena con unas 536 imágenes en vez de 607, a que la época está fija en 10 y a que los
  umbrales son comunes a cinco modelos distintos. Afecta por igual a R1 y E2.
- Una sola semilla por partición. Con tres semillas en val, (a) no había sido concluyente
  (+0.022, IC −0.015 a 0.046); la CV tiene unas 7 veces más imágenes.

**FROC del promedio (escrito el 2026-12-17 a las 17:00, antes de correrlo y de ver la CV).**
¿El promedio R1 + E2 detecta más lesiones con las mismas falsas alarmas? ENS solo midió AUPR.
- Comparación primaria: las 435 imágenes de la CV, cada una predicha por modelos que no la
  vieron. Promedio R1 + E2 contra R1. Métrica: sensibilidad por lesión, media de las 4 lesiones
  y de 1, 2, 4 y 8 falsos positivos por imagen. IC 95%, bootstrap pareado por imagen.
- Secundarias, sin decidir con ellas: cada lesión por separado (interesa MA), E2 contra R1, y
  en val (65 imágenes) los 3 R1 y los 6 modelos juntos.
- No cambia la regla de la CV: solo permite afirmar, o no, que se detectan más lesiones.
- Los umbrales son comunes a las 5 particiones, igual que en la AUPR agrupada.
- Control hecho: en 8 imágenes, los conteos de R1 s42 son idénticos a los ya guardados.

**Resultado del FROC (2026-12-17, 23:30): el promedio detecta más lesiones.** Fuentes:
`docs/registro/froc_cv5.json` y `froc_ENS.json`; `scripts/froc_ens_seg_v2.py`,
`scripts/run_froc_ens.sh`.

Sensibilidad en las 435 imágenes de la CV, media de 1, 2, 4 y 8 falsos positivos por imagen:

| | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| R1 | 0.390 | 0.452 | 0.437 | 0.538 | 0.454 |
| E2 | 0.394 | 0.474 | 0.440 | 0.591 | 0.475 |
| Promedio R1 + E2 | 0.419 | 0.498 | 0.458 | 0.597 | 0.493 |
| **Promedio − R1** (IC 95%) | +0.030 (0.018 a 0.040) | +0.046 (0.031 a 0.059) | +0.021 (0.005 a 0.036) | +0.059 (0.038 a 0.082) | **+0.039 (0.030 a 0.047)** |
| E2 − R1 | +0.005 (−0.011 a 0.022) | +0.022 (−0.002 a 0.046) | +0.002 (−0.026 a 0.032) | +0.053 (0.017 a 0.092) | +0.021 (0.005 a 0.037) |

Media de las 4 lesiones por nivel (promedio − R1): 1 FP +0.034 (0.022 a 0.047); 2 FP +0.040
(0.028 a 0.050); 4 FP +0.040 (0.028 a 0.050); 8 FP +0.043 (0.032 a 0.054). En MA: 1 FP +0.011
(−0.004 a 0.022); 2 FP +0.022; 4 FP +0.035; 8 FP +0.051, las tres con IC por encima de 0.

**Lectura.**
- **Primaria positiva:** a igual cantidad de falsas alarmas, el promedio encuentra más
  lesiones que R1, en las cuatro lesiones y en los cuatro niveles.
- Es la primera vez que algo mejora la detección de MA: el promedio lo hace desde 2 FP por
  imagen. E2 solo no (+0.005 en la media), y con 1 FP por imagen detecta menos MA que R1
  (−0.024, IC −0.041 a −0.003).
- El promedio supera a E2 solo por +0.019 en la media y +0.025 en MA, sin IC (no planeado).
  Junto con lo visto en TJDR-UWF, apunta a que el promedio es mejor sistema que E2 solo.
  La ventaja de E2 sobre R1 sale casi toda de SE.
- En val (65 imágenes, secundario): 3 R1 + 3 E2 contra 3 R1, +0.018 (0.009 a 0.035); contra R1
  por separado, +0.043 (0.033 a 0.059); 3 R1 contra R1 por separado, +0.026 (0.017 a 0.033).
- Límite: la sensibilidad sigue siendo baja en términos absolutos. Con 1 falso positivo por
  imagen se detecta el 26% de los MA y el 35% de las lesiones en promedio.

**Exploratorio: promedio R1 + E2 contra E2 solo (2026-12-18, 08:40).** No estaba planeado:
se agregó después de ver la CV y el FROC, para informar la elección del sistema final. IC 95%
sin corrección; no decide nada por sí solo. Mismos datos, sin volver a predecir (los
resultados anteriores de los dos JSON quedaron idénticos al recalcular).

| Promedio − E2 | MA | HE | EX | SE | Media |
|---|---:|---:|---:|---:|---:|
| AUPR, 435 imágenes de la CV | +0.006 (−0.001 a 0.013) | +0.004 (−0.026 a 0.037) | +0.018 (0.008 a 0.028) | +0.006 (−0.023 a 0.033) | +0.009 (−0.003 a 0.020) |
| AUPR, sin las 65 de val | +0.005 (−0.003 a 0.013) | +0.001 (−0.028 a 0.036) | +0.022 (0.009 a 0.033) | +0.016 (−0.006 a 0.037) | +0.011 (0.001 a 0.022) |
| AUPR, TJDR-UWF (237) | +0.084 (0.046 a 0.130) | −0.001 (−0.035 a 0.037) | −0.015 (−0.057 a 0.024) | +0.051 (0.015 a 0.087) | +0.029 (0.010 a 0.050) |
| FROC, sensibilidad media de 1 a 8 FP | +0.025 (0.015 a 0.031) | +0.024 (0.011 a 0.036) | +0.019 (0.003 a 0.032) | +0.007 (−0.019 a 0.029) | +0.019 (0.008 a 0.026) |

Por dataset (AUPR media): DDR +0.014 (0.001 a 0.029); IDRiD −0.002 (−0.015 a 0.015).
Fuentes: `exploratorio_promedio_menos_E2` en `cv5_seg_v2.json` y `R1+E2 - E2` en `froc_cv5.json`.

**Lectura.** En AUPR sobre la muestra principal, el promedio y E2 solo no se distinguen. Pero el
promedio detecta más MA, HE y EX a igual cantidad de falsas alarmas y corrige la caída de E2 en
MA en TJDR-UWF. Cuesta el doble al predecir. **Sugerencia (decide el usuario): usar el promedio
R1 + E2 como sistema de segmentación y E2 como modelo único de referencia.** Antes de evaluarlo
en test haría falta definir sus umbrales en val y tener la autorización para usar el test.


### Sistema final de segmentación v2 (decisión del 2026-12-18, 09:10)

El usuario delegó la elección ("lo que consideres la mejor opción sin salir del alcance").
**Sistema elegido: promedio de probabilidades de R1 s42 y E2 s42** (`best.pt` de cada uno, con
su escala y TTA de espejos).
- Es la combinación que validó la CV (un R1 y un E2, semilla 42, fijada antes de la CV) y
  la del FROC. No se eligen semillas mirando val.
- Dos modelos y no seis: en val el Dice CV fue 0.608 con el par y 0.607 con los seis, y el par
  cuesta 2 veces en lugar de 6.
- E2 s42 queda como modelo único de referencia, para informar cuánto aporta el promedio.
- Sigue siendo validación técnica retrospectiva; no cambia el alcance de la tesis.

**Umbrales (escrito antes de calcularlos).** Mismo procedimiento que los modelos únicos:
`eval_seg_v2.py` ajusta en val DDR + IDRiD (65 imágenes) el umbral que maximiza el Dice
agrupado de cada lesión, y guarda `eval_val.json` con los umbrales en
`checkpoints/seg_v2_sistema_r1e2/`. Controles: con un solo checkpoint, el evaluador modificado
debe reproducir `eval_val.json` de R1 s42; con los dos, los histogramas deben coincidir con
`seg_v2_ens_r1e2_a` de ENS.

**Resultado en val (2026-12-18, 10:15).** Fuente: `checkpoints/seg_v2_sistema_r1e2/eval_val.json`.
Controles: el evaluador modificado reproduce exactamente `eval_val.json` y los histogramas de
R1 s42, y los histogramas del par son idénticos a `seg_v2_ens_r1e2_a`.

| Val DDR + IDRiD (65) | R1 s42 | E2 s42 | Sistema R1 + E2 |
|---|---:|---:|---:|
| AUPR media (IC 95%) | 0.580 (0.494 a 0.628) | 0.609 (0.517 a 0.658) | 0.620 (0.538 a 0.665) |
| AUPR MA / HE / EX / SE | 0.346 / 0.603 / 0.790 / 0.583 | 0.368 / 0.617 / 0.819 / 0.632 | 0.376 / 0.639 / 0.817 / 0.649 |
| Dice agrupado, umbral por CV | 0.568 | 0.607 | 0.608 |
| Dice por imagen con la lesión | 0.492 | 0.533 | 0.526 |
| Falsa alarma en imágenes sin la lesión | 0.455 | 0.361 | 0.452 |
| Sensibilidad por lesión | 0.472 | 0.477 | 0.484 |
| Falsos positivos por imagen | 4.95 | 4.06 | 4.08 |
| AUPR media en TJDR-UWF (37) | 0.380 | 0.401 | 0.444 |

Umbrales del sistema (probabilidad): MA 0.126, HE 0.169, EX 0.126, SE 0.281.

Lectura: son las mismas 65 imágenes con que se eligieron las épocas, así que estos valores son
optimistas y no sirven para comparar. Las comparaciones válidas son las de la CV y el FROC. En
val, el sistema marca alguna lesión en más imágenes sin ella que E2 (0.452 contra 0.361, sobre
todo HE); conviene mirarlo en test.

**Test (ejecutado una vez el 18/12; ver abajo).** Script: `scripts/run_test_seg_v2.sh`. Se
niega a correr sin `AUTORIZACION_TEST=si` y si el test ya fue evaluado. No incluye
`eval_seg_v2.py --compare`, porque su Dice ajusta umbrales sobre los datos que compara.

**Autorización (2026-12-18, 10:30):** el usuario respondió "Sí, correr el test". Se corre una
vez con `AUTORIZACION_TEST=si bash scripts/run_test_seg_v2.sh`, sin cambios posteriores al
sistema ni a los umbrales.

**Resultado en test (2026-12-18, 10:46 a 12:14).** Fuentes: `eval_test.json` en
`checkpoints/seg_v2_sistema_r1e2/`, `seg_v2_e2_s42/` y `seg_v2_r1_s42/`; diferencias en
`docs/registro/test_seg_v2.json` (`scripts/test_seg_v2_difs.py`). 252 imágenes (DDR 225 +
IDRiD 27). Imágenes con cada lesión: MA 151, HE 221, EX 198, SE 56. Umbrales de val, sin
ningún ajuste.

| Test DDR + IDRiD (252) | R1 s42 | E2 s42 | **Sistema R1 + E2** |
|---|---:|---:|---:|
| **AUPR media (IC 95%)** | 0.464 (0.414 a 0.507) | 0.517 (0.465 a 0.559) | **0.524 (0.476 a 0.562)** |
| AUPR MA / HE / EX / SE | 0.257 / 0.486 / 0.662 / 0.451 | 0.320 / 0.528 / 0.693 / 0.526 | 0.310 / 0.535 / 0.696 / 0.554 |
| Dice agrupado (umbral de val) | 0.494 | 0.542 | 0.540 |
| Dice por imagen con la lesión | 0.413 | 0.446 | 0.443 |
| Falsa alarma en imágenes sin la lesión | 0.512 | 0.595 | 0.561 |
| Sensibilidad por lesión | 0.433 | 0.451 | 0.452 |
| Precisión por lesión | 0.520 | 0.550 | 0.545 |
| Falsos positivos por imagen | 6.81 | 5.72 | 5.94 |

Diferencias de AUPR media, IC 95% por bootstrap pareado de imágenes (descriptivas: el sistema
ya estaba elegido y el test no decide nada):

| | Test (252) | DDR (225) | IDRiD (27) |
|---|---:|---:|---:|
| Sistema − R1 | +0.060 (0.046 a 0.072) | +0.045 (0.032 a 0.055) | +0.058 (0.039 a 0.074) |
| Sistema − E2 | +0.007 (−0.009 a 0.024) | +0.008 (−0.006 a 0.022) | +0.012 (−0.008 a 0.040) |
| E2 − R1 | +0.053 (0.025 a 0.077) | +0.038 (0.012 a 0.059) | +0.046 (0.005 a 0.079) |

AUPR media por dataset: DDR 0.364 / 0.401 / 0.409 e IDRiD 0.566 / 0.612 / 0.625 (R1 / E2 /
sistema). Sistema − R1 por lesión: MA +0.054, HE +0.049, EX +0.034, SE +0.103, todas con IC
por encima de 0.

**Lectura.**
- El test reproduce lo que mostró la CV: E2 y el sistema superan a R1 con claridad, también en
  DDR sola, y entre el sistema y E2 la diferencia en AUPR no es concluyente.
- En MA, sobre el test completo el sistema queda levemente por debajo de E2 (−0.010, IC −0.021
  a −0.000), pero por encima en DDR (+0.003) y en IDRiD (+0.008) por separado. La AUPR agrupada
  mezcla las escalas de probabilidad de los dos datasets; no conviene leer esa diferencia como
  una desventaja.
- La caída de val (0.620) a test (0.524) es esperable: las épocas y los umbrales se eligieron
  en val. DDR es mucho más difícil que IDRiD (0.409 contra 0.625).
- Con los umbrales de val, el sistema y E2 dan alguna falsa alarma en más de la mitad de las
  imágenes sin la lesión (0.56 y 0.60). R1 está en 0.51, pero porque detecta menos.

**Límites que hay que declarar en la tesis.**
- El test no es intacto: se consultó muchas veces en v1 (mDice 0.5059). Las cifras de v1 usaban
  otro recorte (D2) y otras métricas, así que no son comparables con estas.
- En IDRiD_61, 48 416 píxeles de HE (0.5% de toda la HE del test) quedan fuera del recorte, que
  usa solo la imagen. Esos píxeles no cuentan como errores. En train y val no pasa en ninguna
  imagen.
- Una semilla por modelo y 27 imágenes de IDRiD: los IC por dataset son anchos.
- Es validación técnica retrospectiva; no permite afirmar utilidad clínica. Una sola vez, con los umbrales anteriores:
`prepare_seg_v2.py --test` y luego `eval_seg_v2.py --split test` sobre el sistema, E2 s42 y
R1 s42. Se informa AUPR media con IC 95%, las secundarias del protocolo y TJDR-UWF aparte. El
test no es intacto: fue consultado muchas veces en v1, y hay que declararlo en la tesis.

### EL — Deformación elástica (escrito el 2026-12-18, 12:55, antes de correrlo)

Origen: lista de la reunión con el tutor ("agregar aumentación deformable"). Elegido por el
usuario entre las opciones viables; plan aprobado con una sola intensidad.

- **Cambio único sobre E2** (base de v2): a la mitad de los parches de entrenamiento se le
  aplica una deformación elástica. Desplazamientos aleatorios en una grilla de 4×4 puntos, con
  desvío de 10 px, interpolados con cúbica a todo el parche de 512 px. La imagen se interpola
  en forma bilineal y la máscara por vecino más cercano, con el mismo campo y bordes reflejados.
  Hoy los aumentos son solo espejos, giros de 90° y brillo/contraste. Config:
  `configs/seg_v2_el.yaml`; código: `elastic_deform` en `src/data/seg_v2.py`.
- **Intensidad medida antes de entrenar** (200 campos al azar, sin datos): estiramiento típico
  del 5% (mediana por píxel), pero el máximo de cada parche llega a 0.35 de mediana (p95
  0.48). El desplazamiento máximo por parche es de 28 px de mediana. Un MA de 10 px conserva
  entre 0.76 y 1.22 veces su área (p5 a p95; extremos 0.70 y 1.44). En el plan se había
  estimado "~6%": vale para el estiramiento típico, no para el máximo. Los parámetros aprobados
  no se cambian.
- **Control visual:** `docs/registro/figs/elastica_control.png`
  (`scripts/fig_elastic_seg_v2.py`). Las máscaras siguen a las lesiones y los vasos quedan
  creíbles; el borde de la retina se ondula un poco.
- **Pruebas:** con desvío 0 el parche no cambia; la máscara no inventa valores y cada lesión
  conserva un área parecida; sin `elastic` en la config el muestreo es idéntico al de antes.
- **Comparación primaria:** CV de 5 particiones (las mismas de la Enmienda 3), semilla 42,
  época fija 10. Se entrenan solo los 5 modelos E2 + EL; los de E2 ya existen. AUPR agrupada
  media de E2 + EL menos E2 sobre las 435 imágenes de DDR + IDRiD, IC 95% por bootstrap pareado
  por ojo (2000 réplicas).
- **Regla:** si el IC queda por encima de 0, EL entra en la receta. Si no, se registra como
  negativo. No reemplaza al sistema final por sí solo: cambiarlo obligaría a usar el test por
  segunda vez. Si es positivo, se propone entrenar E2 + EL con 3 semillas en train completo y
  decidir entonces.
- **Secundarias, sin decidir con ellas:** cada lesión (interesa MA), DDR e IDRiD por separado,
  sin las 65 de la val original, TJDR-UWF, por partición, y FROC (sensibilidad media de 1, 2, 4
  y 8 FP por imagen).
- No usa el test.

**Resultado (corrida del 18/12, 12:57 a 16:27; `docs/registro/cv5_EL_vs_E2.json`).** Los 5
modelos terminaron las 10 épocas sin errores (pérdida final 0.144 a 0.153).

| AUPR, E2 + EL − E2 | n | MA | HE | EX | SE | **Media** |
|---|---:|---:|---:|---:|---:|---:|
| **DDR + IDRiD (primaria)** | 435 | −0.005 [−0.013, +0.002] | −0.013 [−0.049, +0.024] | +0.020 [+0.005, +0.038] | −0.009 [−0.036, +0.022] | **−0.002 [−0.015, +0.012]** |
| Sin las 65 de la val original | 370 | −0.007 | −0.022 | +0.023 | −0.019 | −0.006 [−0.021, +0.008] |
| DDR | 381 | −0.006 | −0.006 | +0.011 | −0.019 | −0.005 [−0.021, +0.011] |
| IDRiD | 54 | −0.002 | −0.024 | +0.022 | −0.002 | −0.001 [−0.020, +0.019] |
| TJDR-UWF | 237 | +0.015 | −0.048 [−0.086, −0.010] | +0.038 | −0.007 | −0.000 [−0.024, +0.022] |

- AUPR media de referencia y variante: 0.5605 y 0.5587.
- Por partición (E2 → E2 + EL): 0.600 → 0.573, 0.513 → 0.533, 0.501 → 0.515, 0.589 → 0.591,
  0.617 → 0.616. Dos suben, una baja y dos quedan igual.
- FROC, sensibilidad media de 1 a 8 FP por imagen: +0.001 [−0.008, +0.009]. MA −0.002, EX
  +0.011, ambas con IC que cruza 0.

**Decisión según la regla: negativo.** El IC de la primaria cruza 0, así que EL no entra en la
receta y no se entrenan semillas en train completo.

- **Lectura.** Con esta intensidad, la deformación elástica no cambia la segmentación. La única
  diferencia con IC fuera de 0 a favor es EX (+0.020). Es secundaria, entre más de veinte
  comparaciones, y no alcanza para decidir; si se quisiera seguir, sería una hipótesis nueva
  a probar con otra corrida.
- **MA no mejora** (−0.005 [−0.013, +0.002]), que era la lesión que más interesaba.
- **Límite.** Se probó una sola intensidad, como se aprobó. Este resultado no descarta otras
  intensidades ni otras formas de aumento.

### Diagnóstico de MA (2026-12-18, descriptivo, sin decisión)

Objetivo: entender de dónde sale la AUPR baja de MA antes de proponer otra variante ("priorizar
lo que peor funciona"). Se usan los conteos ya guardados del sistema R1 + E2 en las fotos no
vistas de la CV de 5 (`seg_v2_mix_cv{k}`). No se entrena nada ni se usa el test. Script:
`scripts/diag_ma_cv5.py` → `docs/registro/diag_ma_cv5.json`. Son estimaciones puntuales, sin IC.

- **AUPR de MA:** 0.370 en DDR + IDRiD, 0.299 en DDR y 0.424 en IDRiD. Con recall 0.5, la
  precisión es 0.27 en DDR y 0.43 en IDRiD.
- **La métrica agrupada pesa más a IDRiD.** Sus 54 fotos aportan el 61% de los píxeles de MA,
  contra 381 fotos de DDR. La mediana es de 9652 px de MA por foto en IDRiD y de 582 en DDR,
  sobre todo por la resolución. No cambia ninguna decisión ya tomada, porque se fijó así antes
  de ver resultados, pero conviene decirlo al reportar MA.
- **Los falsos positivos se concentran.**
  - Al umbral de Dice máximo, solo el 1.9% de los píxeles falsos positivos cae en las 69 fotos
    sin MA. El sistema casi no inventa MA donde no hay.
  - El 63% cae en el 10% de las fotos con más falsos positivos (29 de IDRiD y 14 de DDR). Son
    fotos con muchas MA. Desde acá no se puede separar si son MA sin marcar, bordes o lesiones
    vecinas; haría falta mirarlas.
- **FROC de MA a 8 FP por foto:** 0.60 en DDR y 0.48 en IDRiD. Por cantidad de MA en la foto:
  0.70 con 1 a 5, y 0.57 con 6 a 20 y con más de 20.
- **Lesiones que el sistema no ve nunca.** La probabilidad queda por debajo de ~1e-7 en todos
  sus píxeles, así que no aparecerían con ningún umbral. Son el 11.6% de las MA de DDR, en 161
  fotos, y el 4.4% de las de IDRiD. Coincide con el ~10% que ya había encontrado E3 en la v1
  (`docs/E3_MA_TWO_STAGE.md`).
- **Mirada a 8 de ellas** (`docs/registro/figs/ma_no_vistas.png`, `scripts/fig_ma_no_vistas.py`).
  Son 8 fotos de DDR al azar con semilla 0, con los modelos de su partición. Control: los
  conteos recalculados coinciden con `val_froc.npz`. A simple vista, que no es un juicio
  clínico:
  - 3 tienen una mancha oscura clara en el canal verde y son errores del modelo: 007-4680-200,
    de 192 px; 007-4090-200, al lado de un exudado; y 007-5063-300.
  - 4 son marcas de 3 a 12 px donde no se distingue nada a esta escala.
  - 1, de 108 px junto a un vaso, es dudosa.
  - En los recortes de DDR se ven bloques de compresión JPEG del tamaño de una MA.
  - Con 8 casos esto sirve para orientar, no para estimar proporciones.
- **Lectura.**
  - En DDR, parte del techo de MA parece venir de marcas que no se distinguen en la foto, y
    eso no lo arregla ningún modelo.
  - La otra parte son MA visibles con probabilidad casi 0.
  - Un detector de MA (YOLACT o RF-DETR) solo ayudaría con la segunda parte. La v1 ya probó un
    filtro de candidatos en dos etapas sin mejora (E3).
  - Validar las marcas de DDR exigiría un lector experto, y eso está fuera del alcance actual.

### Error encontrado en la v1: el DAT "inicializado desde el clasificador" arrancó al azar (2026-12-18)

- El checkpoint del clasificador (`dat_tiny_512/best.pt`) guarda los pesos con el prefijo
  `backbone.`. `DATExtractor` los cargaba con `strict=False` sin quitar el prefijo, así que no
  cargaba ninguno y no avisaba (0 de 219 nombres coinciden).
- Comprobación sobre el checkpoint guardado `seg_dat_clasinit/best.pt`: la similitud coseno del
  primer filtro (`patch_proj.0`) con el clasificador es 0.011, y con ImageNet 0.009. El DAT
  inicializado con ImageNet en la v1 (`seg_dat_patch`) da 0.998: ese sí cargó.
- **Consecuencia.** La conclusión de `PLAN_JOINT_DAT.md` ("la inicialización fundus-específica
  no aporta", 0.379 contra 0.377) en realidad comparó pesos al azar contra ImageNet. No dice
  nada sobre el clasificador. Con autorización del autor, se agregó una nota de corrección
  debajo de esa conclusión (2026-12-18), sin borrar el texto original.

### SD — El DAT del clasificador como encoder del segmentador (escrito el 2026-12-18, 20:00, antes de correrlo)

Origen: decisión del usuario. La segmentación debe usar como backbone el mismo DAT de la
clasificación, eje de la tesis. Contexto y literatura en `docs/LITERATURA_SEG_DAT.md`.

- **Cambio sobre E2: solo el encoder.**
  - Es el DAT-Tiny del clasificador, `checkpoints/dat_tiny_512/best.pt` (QWK 0.824 en EyePACS
    val), con todos sus pesos salvo la cabeza de clasificación. Incluye las tablas de posición
    relativa, por eso se usa `img_size` 512 y ventana 8, igual que al clasificar.
  - El encoder se ajusta para segmentar (no se congela). El clasificador no se toca.
  - Decoder HR-FPN de 128 canales. El resto es idéntico a E2: retina a 2048 px, parches de 512,
    batch 2, FocalDice, EMA 0.999, bf16, aumentos, AdamW, coseno sobre 20 épocas.
  - Config: `configs/seg_v2_sd.yaml`.
- **Carga verificada antes de entrenar:** se cargan todos los pesos del encoder; falta solo
  `cls_head`. El cargador ahora quita el prefijo y falla si carga menos del 90%.
  *[Corrección del 19/12: el umbral implementado es 85%. Con 90% fallaría la carga de ImageNet,
  que carga 195 de 217 (0.899). No afecta a SD, que carga los 217.]*
- **Costo medido** (RTX 4060, batch 2, parches de 512): 170 ms por paso y 2.5 GB de pico,
  contra 80 ms y 1.6 GB de E2.
- **Piloto de tasa de aprendizaje.**
  - Dos valores: 1e-4 (la de E2) y 3e-4 (la del DAT en la v1).
  - Se entrena en `seg_v2_train` hasta la época 10 de 20, el mismo régimen que la CV, y se evalúa
    `final.pt` en `seg_v2_val` con TTA.
  - Se elige la mayor AUPR media en DDR + IDRiD; con empate exacto, 1e-4.
  - La elección es automática y no usa la CV ni el test.
- **Comparación primaria.**
  - La misma CV de 5 que EL: semilla 42, época fija 10.
  - SD − E2 en AUPR media sobre las 435 fotos de DDR + IDRiD, con IC 95% por bootstrap pareado
    por ojo.
  - El piloto mira las 65 fotos de la val original, así que se informa también el subconjunto
    sin ellas.
- **Reglas.**
  - **Superioridad:** si el IC queda por encima de 0, SD es mejor que E2.
  - **No inferioridad:** si el límite inferior del IC queda por encima de −0.02, SD no es peor
    que E2.
  - Si no se cumple ninguna, SD es inferior o no concluyente, según el IC.
  - El margen de −0.02 es provisorio. El usuario lo va a acordar con el tutor. Si cambia, se
    registra como enmienda antes de correr la comparación de la CV.
- **Secundarias, sin decidir con ellas:** cada lesión (interesa MA), DDR, IDRiD, TJDR-UWF, cada
  partición y FROC. Después, el ensamble R1 + E2 + SD contra R1 + E2.
- **Test.** No se usa. Si SD pasara a ser el sistema final de segmentación, haría falta un
  segundo uso del test, a decidir con el tutor (ver `LITERATURA_SEG_DAT.md`, §3).

**Resultado (corrida del 18/12 20:02 al 19/12 05:38; `scripts/run_sd.sh`).**

- **Piloto de tasa** (`docs/registro/sd_piloto.json`). AUPR media en `seg_v2_val`: 0.6252 con
  1e-4 y 0.6024 con 3e-4. Se eligió 1e-4 por la regla, la misma tasa que E2.
- **Controles.** Los 5 modelos de la CV cargaron los 217 pesos del clasificador y terminaron
  las 10 épocas sin errores (pérdida final 0.125 a 0.132; E2 terminaba en 0.144 a 0.153 con la
  misma pérdida). El clasificador se entrenó solo con EyePACS
  (`checkpoints/dat_tiny_512/dat_tiny_512.yaml`), así que no vio ninguna foto ni máscara de
  DDR o IDRiD.

Comparación primaria y secundarias (`docs/registro/cv5_SD_vs_E2.json`):

| AUPR, SD − E2 | n | MA | HE | EX | SE | **Media** |
|---|---:|---:|---:|---:|---:|---:|
| **DDR + IDRiD (primaria)** | 435 | +0.038 [+0.027, +0.050] | +0.078 [+0.028, +0.134] | +0.045 [+0.030, +0.061] | +0.017 [−0.015, +0.054] | **+0.045 [+0.029, +0.061]** |
| Sin las 65 de la val original | 370 | +0.041 | +0.068 | +0.050 | +0.016 | +0.044 [+0.025, +0.063] |
| DDR | 381 | +0.032 | +0.106 | +0.068 | +0.027 | +0.058 [+0.033, +0.084] |
| IDRiD | 54 | +0.056 | +0.040 | +0.032 | +0.007 | +0.034 [+0.018, +0.048] |
| TJDR-UWF | 237 | −0.001 | +0.067 [+0.008, +0.131] | +0.026 | −0.032 | +0.015 [−0.020, +0.060] |

- AUPR absolutas en DDR + IDRiD, E2 → SD:
  - MA 0.364 → 0.402
  - HE 0.545 → 0.623
  - EX 0.729 → 0.774
  - SE 0.604 → 0.621
  - **Media 0.5605 → 0.6051**
- En DDR, MA pasa de 0.291 a 0.323.
- Por partición (E2 → SD): 0.600 → 0.617, 0.513 → 0.582, 0.501 → 0.574, 0.589 → 0.623,
  0.617 → 0.638. Sube en las cinco.
- FROC, sensibilidad media de 1 a 8 FP por imagen: +0.038 [+0.021, +0.055].
  - MA +0.035 [+0.022, +0.045], de 0.394 a 0.429.
  - HE +0.029 y SE +0.098, con IC por encima de 0.
  - EX −0.011 [−0.041, +0.024]: cruza 0.

**Decisión según la regla: superioridad.** El IC de la primaria queda entero por encima de 0.
La regla de no inferioridad, con su margen provisorio, no hizo falta.

**Comparación exploratoria, no registrada antes de correr: SD solo contra el sistema actual
R1 + E2** (`docs/registro/cv5_SD_vs_R1E2_exploratorio.json`). No decide nada.
- Media +0.036 [+0.021, +0.052]: de 0.569 a 0.605. MA +0.032 [+0.018, +0.046].
- Sube en las cinco particiones; en la 4 casi empata (0.635 → 0.638).
- En TJDR-UWF, en cambio, SD queda debajo en MA: −0.085 [−0.154, −0.024]. La media da −0.015
  [−0.052, +0.030].

**Secundaria registrada: ensamble R1 + E2 + SD contra R1 + E2** (19/12, 05:41 a 08:04;
`scripts/run_sd_ens.sh` → `docs/registro/cv5_mix3_vs_mix.json`). Promedia las probabilidades
de los tres modelos de cada partición sobre sus fotos no vistas.

| AUPR, R1 + E2 + SD − R1 + E2 | n | MA | HE | EX | SE | **Media** |
|---|---:|---:|---:|---:|---:|---:|
| DDR + IDRiD | 435 | +0.031 [+0.025, +0.037] | +0.064 [+0.039, +0.089] | +0.030 [+0.022, +0.041] | +0.044 [+0.030, +0.060] | **+0.042 [+0.034, +0.050]** |
| Sin las 65 de la val original | 370 | +0.032 | +0.059 | +0.032 | +0.043 | +0.042 [+0.033, +0.051] |
| DDR | 381 | +0.022 | +0.067 | +0.053 | +0.064 | +0.051 [+0.039, +0.063] |
| IDRiD | 54 | +0.041 | +0.060 | +0.015 | +0.027 | +0.036 [+0.026, +0.043] |
| TJDR-UWF | 237 | −0.007 [−0.028, +0.015] | +0.078 | +0.073 | +0.012 | +0.039 [+0.022, +0.058] |

- **AUPR media en DDR + IDRiD:** 0.569 con R1 + E2 y 0.611 con el ensamble. MA pasa de 0.370
  a 0.401.
- **Por partición** (R1 + E2 → R1 + E2 + SD): 0.586 → 0.625, 0.552 → 0.595, 0.517 → 0.564,
  0.588 → 0.632, 0.635 → 0.658. Sube en las cinco.
- **TJDR-UWF.** A diferencia de SD solo, el ensamble mejora la media (+0.039). En MA queda
  igual: el IC cruza 0.
- **Contra SD solo**, sin IC: 0.611 contra 0.605. Sumar R1 y E2 a SD agrega poco en DDR +
  IDRiD.
- **Límite.** El ensamble tiene tres modelos y la referencia dos, así que parte de la ganancia
  puede venir solo de promediar más modelos. No hay FROC del ensamble: no estaba en el plan.

**Lectura.**
- Con el DAT del clasificador como encoder, el segmentador mejora en todas las lesiones salvo
  SE, donde el IC cruza 0. También mejora en MA, la que peor funciona.
- **No se puede atribuir la mejora al entrenamiento de clasificación.** SD cambia a la vez la
  arquitectura (DAT de 29.6M parámetros contra EfficientNet-B2 de 8.2M) y la inicialización.
  Para separarlas falta el brazo SD1: el mismo DAT con pesos de ImageNet.
- Va en contra de lo que mostraba la v1 (DAT 0.35 contra EfficientNet 0.43 en test), pero
  aquella comparación usaba parches de 256 y otra receta. Además, el DAT "desde el
  clasificador" de la v1 arrancó al azar (ver la sección anterior).
- La tasa se eligió mirando las 65 fotos de la val original, que también están en la CV. Sin
  ellas la diferencia es la misma (+0.044).
- En TJDR-UWF, una base externa de otro tipo de cámara, la mejora es más chica y solo HE tiene
  IC fuera de 0.
- Es validación técnica retrospectiva. No dice nada sobre utilidad clínica.
- **El test no se usó.** El sistema final sigue siendo R1 + E2, con su único uso del test el
  18/12. Que SD pase a ser el sistema final exige decidir con el tutor un segundo uso del test.

## 5. Etiquetas de IDRiD en explicabilidad (2026-12-17)

**Problema.** Las evaluaciones de explicabilidad usan las 81 fotos de la parte
*Segmentation* de IDRiD con el grado de la parte *Disease Grading*. Las dos partes
numeran las fotos por separado: `IDRiD_01` de una es `IDRiD_102` de la otra.
`prepare_idrid.py` las une por número. La Enmienda 4 de `docs/XAI_PROTOCOLO.md`
(2026-10-22) corrigió la mezcla de train y test, pero mantuvo esa unión, así que
las etiquetas siguieron mal.

**Método.** `scripts/match_idrid_labels.py` busca cada foto por contenido y la compara
píxel a píxel. Hay un corte claro: 60 fotos difieren en 1.4 niveles de gris o menos
de su par; la siguiente difiere en 3.9. Resultado en
`docs/registro/idrid_etiquetas_por_contenido.csv`.

- 60 de 81 identificadas. Las otras 21 no tienen una copia en *Disease Grading*:
  no se les puede asignar grado y no deben usarse en métricas que lo necesiten.
- `IDRiD_69` aparece dos veces en *Disease Grading*, con grados 4 y 3: se excluye.
- De las 59 restantes, solo 26 tenían el grado correcto en `idrid_seg.csv`.

**Efecto en el clasificador** (predicciones ya guardadas en
`x2_causal_report.json`, sin volver a correr el modelo; n = 59):

| Etiqueta | Accuracy (IC 95%) | QWK (IC 95%) |
|---|---:|---:|
| La usada hasta ahora | 0.288 (0.169–0.407) | −0.047 (−0.211 a 0.134) |
| Por contenido | 0.559 (0.424–0.678) | 0.472 (0.282–0.624) |

**Lectura.** La conclusión de que el clasificador falla casi por completo en IDRiD
salía de las etiquetas. El error real es que sobrestima el grado 2 (20 de 37
predichos como 3) y subestima el 4 (6 de 8 predichos como 3). Límite: en estas 59
fotos no hay ningún ojo de grado 0 o 1, así que no mide el rango completo.

### Recálculo (2026-12-17, autorizado)

`scripts/recalc_xai_idrid.py` corre los evaluadores originales, sin modificarlos, con las
59 fotos y los parámetros de `docs/XAI_EVALUACION.md` §8. Reportes completos en
`checkpoints/dat_tiny_512/xai_v3_idrid/`; resumen con IC en
`docs/registro/xai_idrid_recalculo.json`. Los originales (`xai_v2/`, `idrid_seg.csv`) no
se tocaron (verificado por md5).

- Se reutilizan los mapas con target = predicho: no dependen del grado. Se regeneran los
  de target = grado verdadero.
- X2 y DAS se re-resumen desde los valores por imagen ya guardados.
- No se recalculan sanity, estabilidad, DDR ni X3: no usan el grado de IDRiD. X3 además
  evaluaría el segmentador sobre test.
- De las 59 fotos, 45 son de train y 14 de test de *Segmentation*. Acá se evalúa el
  clasificador, entrenado en EyePACS; ningún segmentador se corrió sobre ellas.

**Conclusiones que cambian**

| Afirmación publicada | Publicado (n) | Recalculado (n) | Queda |
|---|---:|---:|---|
| El clasificador falla en IDRiD (QWK) | −0.045 (81) | 0.472 (59) | Cae: desempeño moderado |
| Deform-CAM correlaciona con el efecto de borrar lesiones, en aciertos (ρ) | 0.502 (23) | 0.115, IC −0.256 a 0.491 (33) | Cae: sin evidencia de correlación |
| Explicar el grado verdadero empeora Deform-CAM (PG) | −0.111, IC −0.185 a −0.037 (81) | +0.017, IC 0.000 a 0.068 (59) | Cae: casi idéntico a explicar el predicho |
| Reinhard mejora IDRiD (QWK, C2) | −0.064 → +0.054 (81) | 0.452 → 0.227 (59) | Se invierte: empeora, como en DDR |
| Grad-CAM++ supera a Deform-CAM en PG, en aciertos | 0.435 vs 0.261 (23) | 0.273 vs 0.303 (33) | Cae |

**Conclusiones que se mantienen** (Deform-CAM = `density_cam`)

| n = 59; fidelidad 50; ROAD 25 | PG ↑ | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ |
|---|---:|---:|---:|---:|---:|
| Deform-CAM | 0.390 | **0.165** | 0.132 | 0.431 | **0.131** |
| Grad-CAM++ | 0.170 | 0.071 | 0.194 | 0.516 | 0.191 |
| HiResCAM | 0.186 | 0.070 | 0.195 | **0.524** | 0.190 |
| IG | **0.729** | 0.134 | **0.109** | 0.516 | 0.230 |

- Deform-CAM gana en EPG contra todos, también en aciertos, e IG gana en PG.
- En ROAD, la ventaja de Deform-CAM sobre Grad-CAM++ ahora es concluyente (0.060, IC
  0.015 a 0.095). Puede deberse a que cambió la muestra de 25 fotos, no a las etiquetas.
- El modelo usa las lesiones: borrarlas baja la probabilidad predicha 0.267, contra 0.006
  al borrar una región al azar. Borrar solo MA casi no la cambia (0.010).
- X1 sigue negativo: 0 de 4 métricas mejoran y PG cae 0.390.

**Límites.**
- Las 59 fotos son de grado 2, 3 o 4. Por eso "RD≥1" coincide con "todas" y no se mide
  nada en ojos sanos o leves. QWK y AUC macro no son comparables con los de un conjunto
  con los cinco grados.
- Publicado y recalculado difieren en las etiquetas y también en las fotos (81 contra 59).
  Control con las mismas 59 fotos y las etiquetas viejas: la correlación da 0.451 y PG
  en aciertos 0.412 (Grad-CAM++) vs 0.235 (n = 17), así que esos dos cambios vienen de
  las etiquetas. La caída con el grado verdadero da −0.068 (IC −0.153 a 0.000): viene
  solo en parte de ellas.
- En Reinhard no se separó ese efecto, y los QWK son estimaciones puntuales, sin IC.

**Documentos actualizados (2026-12-17).** `XAI_EVALUACION.md`, `XAI_PROTOCOLO.md` (Enmienda
5), `REGISTRO_EXPERIMENTOS.md`, `IDRID_FINETUNE.md`, `HANDOVER.md` y `README.md`. Las
tablas de IDRiD que no usan el grado conservan n = 81, con su control en n = 59.

**Origen del error corregido (2026-12-17, autorizado).**
- `prepare_idrid.py` toma el grado del cruce por contenido. `data/splits/idrid_seg.csv`
  tiene las 81 fotos, con el grado vacío en 22. La versión incorrecta se conserva en
  `configs/splits/idrid_seg_enmienda4_incorrecto.csv`.
- `eval_xai_faithfulness.py` acepta fotos sin grado: las usa en localización y las excluye
  al estratificar la fidelidad. Elige la misma muestra de 50 que el recálculo.
- Figuras de X0-bis rehechas con `scripts/fig_xai_x0bis.py`, con IC. Las anteriores no
  tenían código guardado y están en `xai_v2/figs/etiquetas_incorrectas/`. La de *oracle*
  comparaba, en RD≥1, barras calculadas sobre fotos distintas.

## 6. Cómo reproducir

```bash
python scripts/audit_seg_v1.py
python scripts/audit_seg_duplicates.py --min-inliers 8 --out docs/registro/seg_duplicados.csv
python scripts/prepare_seg_v2.py
python -m unittest tests.test_seg_v2
python scripts/train_seg_v2.py --config configs/seg_v2_ref.yaml
python scripts/eval_seg_v2.py --checkpoint checkpoints/seg_v2_ref_s42/best.pt
SEEDS="42 43 44" bash scripts/run_seg_v2.sh seg_v2_r1 seg_v2_e2
SEEDS="42" bash scripts/run_seg_v2.sh seg_v2_l1 seg_v2_e1
R1="seg_v2_r1_s42 seg_v2_r1_s43 seg_v2_r1_s44"; E2="seg_v2_e2_s42 seg_v2_e2_s43 seg_v2_e2_s44"
python scripts/compare_seeds_seg_v2.py --a $R1 --b $E2 --out docs/registro/E2x3_vs_R1x3.json
python scripts/compare_seeds_seg_v2.py --a $R1 --b $E2 --conjunto ddr --out docs/registro/E2x3_vs_R1x3_ddr.json
python scripts/froc_seg_v2.py --runs $R1 --b $E2 --out docs/registro/froc_E2x3_vs_R1x3.json
bash scripts/run_ens_seg_v2.sh
python scripts/make_cv5_seg_v2.py
bash scripts/run_cv5_seg_v2.sh
python scripts/compare_cv5_seg_v2.py --out docs/registro/cv5_seg_v2.json
bash scripts/run_froc_ens.sh
python scripts/eval_seg_v2.py --checkpoint checkpoints/seg_v2_r1_s42/best.pt \
  checkpoints/seg_v2_e2_s42/best.pt --out-dir checkpoints/seg_v2_sistema_r1e2
AUTORIZACION_TEST=si bash scripts/run_test_seg_v2.sh  # una sola vez, ya ejecutado (18/12)
python scripts/test_seg_v2_difs.py --out docs/registro/test_seg_v2.json
python scripts/fig_elastic_seg_v2.py
bash scripts/run_cv5_el.sh  # EL: 5 modelos + compare_cv5_variante.py -> cv5_EL_vs_E2.json
python scripts/diag_ma_cv5.py --out docs/registro/diag_ma_cv5.json
python scripts/fig_ma_no_vistas.py --n 8 --out docs/registro/figs/ma_no_vistas.png
bash scripts/run_sd.sh  # SD: piloto de tasa (1e-4 / 3e-4) -> configs/seg_v2_sd.yaml -> CV de 5 -> cv5_SD_vs_E2.json
bash scripts/run_sd_ens.sh  # secundario: ensamble R1 + E2 + SD contra R1 + E2 -> cv5_mix3_vs_mix.json
python scripts/compare_cv5_variante.py --ref 'seg_v2_mix_cv{}' --var 'seg_v2_sd_cv{}_s42' --froc \
  --out docs/registro/cv5_SD_vs_R1E2_exploratorio.json
python scripts/match_idrid_labels.py --out docs/registro/idrid_etiquetas_por_contenido.csv
python scripts/recalc_xai_idrid.py
python scripts/prepare_idrid.py --labels-only
python scripts/compare_xai_idrid.py --out docs/registro/xai_idrid_recalculo.json
python scripts/fig_xai_x0bis.py
```
