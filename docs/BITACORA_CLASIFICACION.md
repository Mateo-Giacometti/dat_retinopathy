# Bitácora de clasificación

Registro cronológico para la tesis, con las mismas reglas que `BITACORA_SEG_V2.md`: cada
experimento se escribe antes de correrlo y se completa con el resultado, sea cual sea.
Validación técnica retrospectiva; no demuestra utilidad clínica.

## 1. Punto de partida (2026-12-17, solo EyePACS val: 3514 fotos, 1757 pacientes)

Modelo: `checkpoints/dat_tiny_512/best.pt`; predicciones guardadas en
`data/logits/eyepacs_val.npz`. QWK con la clase más probable: 0.822.

| Verdad \ Predicho | 0 | 1 | 2 | 3 | 4 | Sensibilidad |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 2515 | 27 | 37 | 0 | 3 | 0.974 |
| 1 | 143 | 66 | 35 | 0 | 0 | 0.270 |
| 2 | 118 | 26 | 338 | 42 | 5 | 0.639 |
| 3 | 1 | 1 | 25 | 59 | 2 | 0.670 |
| 4 | 4 | 0 | 15 | 13 | 39 | 0.549 |

- **Lo que más pesa en el QWK no es el grado 1.** Las 118 fotos de grado 2 predichas como
  0 aportan el 41% del error cuadrático; las 143 de grado 1 predichas como 0, el 13%.
- Separar 0 de 1 es lo más difícil: AUC 0.83, contra 0.95 para detectar grado 2 o más.
- Antecedente: ajustar umbrales ordinales por validación cruzada llevó el QWK de 0.822 a
  ~0.828 (IC 95% de la diferencia −0.003 a 0.018). Cambiar solo la regla de decisión rinde poco.
- El modelo ve la foto reducida a 512 px; los originales tienen una mediana de 3888 px de
  lado mayor (muestra de 60). El segmentador trabaja en la resolución original.
- Límites: hay una sola corrida del clasificador, y su época se eligió con esta misma val.

## 2. Diseño (aprobado el 2026-12-17, con K3 incluido)

**Hipótesis.** Las lesiones chicas se pierden al reducir a 512 px. Sumar lo que detecta el
segmentador en resolución original debería recuperar parte de los grados 1 y 2 que hoy se
predicen como 0.

### Fase 1: sin reentrenar la red

Todos los brazos se ajustan y evalúan en EyePACS val con validación cruzada de 5
particiones por paciente, repetida 5 veces. No se ajustan en train porque la red ya
entrenó con esas fotos y ahí su salida es más segura de lo que sería en fotos nuevas.

| ID | Entrada | Ajuste |
|---|---|---|
| K0 (control) | 5 logits del modelo actual | Regresión logística multinomial |
| K1 | Los mismos 5 logits | Regresión ordinal (probabilidades acumuladas) |
| K2 | 5 logits + lesiones detectadas | Igual que K0 |
| K3 | 5 logits de cada ojo del paciente | Igual que K0 |

- **Lesiones (K2)**: 12 números por foto: cantidad, área relativa a la retina y
  probabilidad máxima de MA, HE, EX y SE. Segmentador R1 semilla 42, sin TTA, con los
  umbrales ya fijados en su validación. No se prueban otras combinaciones.
- **Misma regla de decisión para todos**: el grado que minimiza el costo cuadrático esperado.
  Así no se confunde el efecto de la cabeza con el de los umbrales.
- **K3** no estaba en el plan original. Solo sirve si se tienen fotos de los dos ojos.

**Métrica primaria**: QWK, diferencia con K0, bootstrap pareado por paciente (2000
réplicas). **Criterio**: pasa si la diferencia es positiva y el IC no incluye el 0, con
nivel corregido por los tres brazos (98.3%), y si el AUC de
grado 2 o más no baja de forma concluyente. **Secundarias**: sensibilidad por grado, fotos
de grado 2 predichas como 0, AUC por corte y Brier.

**Detalles fijados antes de correr**: entradas estandarizadas dentro de cada partición;
cantidad como log(1+n), área como log10(fracción + 1e-7) y probabilidad máxima como logit;
regularización L2 con C = 1 en todos los brazos, sin ajustar; se promedian las
probabilidades de las 5 repeticiones; mismas particiones para todos (semillas 0 a 4).

**Qué se puede detectar**: por el antecedente de los umbrales, diferencias de QWK menores
que ~0.01 no se van a distinguir del azar.

### Fase 2: reentrenar, solo si se justifica

K1 cambia solo la última capa. La prueba completa de una cabeza ordinal es entrenar la red
entera con esa pérdida: ~33 min por época, ~11 h por corrida. Se haría una semilla como
filtro y 3 (también del modelo actual) antes de adoptar. Se decide después de la fase 1.

### Confirmación final

APTOS y Messidor-2 ya se consultaron muchas veces. DDR *grading* tiene 12 522 fotos con
grado y solo se usó una parte chica en explicabilidad: puede servir como prueba externa
casi intacta. Habría que excluir las fotos de DDR usadas en segmentación y buscar fotos
repetidas del mismo ojo. Se usaría una vez, con autorización explícita.

## 3. Resultado de la fase 1 (2026-12-17)

Fuente: `docs/registro/cls_fase1.json`. n = 3514 fotos, 1757 pacientes. La extracción de
lesiones tardó 1.26 s por foto (`checkpoints/cls_fusion/lesiones_eyepacs_val.csv`).

| | K0 | K1 ordinal | K2 lesiones | K3 ambos ojos |
|---|---:|---:|---:|---:|
| **QWK** | **0.825** | **0.799** | **0.824** | **0.846** |
| Diferencia con K0 | — | −0.025 | −0.001 | +0.020 |
| IC 98.3% | — | −0.040 a −0.011 | −0.010 a 0.007 | 0.007 a 0.033 |
| AUC grado ≥ 1 | 0.922 | 0.903 | 0.921 | 0.934 |
| AUC grado ≥ 2 | 0.952 | 0.949 | 0.952 | 0.960 |
| AUC grado ≥ 3 | 0.981 | 0.975 | 0.980 | 0.983 |
| AUC grado 4 | 0.976 | 0.956 | 0.973 | 0.979 |
| Sensibilidad grado 0 | 0.948 | 0.942 | 0.947 | 0.955 |
| Sensibilidad grado 1 | 0.328 | 0.242 | 0.336 | 0.328 |
| Sensibilidad grado 2 | 0.578 | 0.446 | 0.573 | 0.605 |
| Sensibilidad grado 3 | 0.614 | 0.602 | 0.602 | 0.659 |
| Sensibilidad grado 4 | 0.408 | 0.056 | 0.408 | 0.493 |
| Grado 2 predicho como 0 | 0.170 | 0.166 | 0.170 | 0.149 |
| Brier (menor es mejor) | 0.221 | 0.261 | 0.224 | 0.211 |

**K1: negativo.** Empeora el QWK. Resume los 5 logits en un solo número, y así pierde
información: casi no predice grado 4. Esto descarta la cabeza ordinal puesta sobre la red
actual; no prueba qué pasaría entrenando la red entera con una pérdida ordinal.

**K2: sin efecto.** La hipótesis no se sostiene: sumar las lesiones no cambia el QWK ni
recupera los grados 2 predichos como 0 (90 de 529, igual que K0).

**K3: pasa el criterio.** Grado 2 predicho como 0: −0.021 (IC 95% −0.038 a −0.004). AUC de grado
≥ 2: +0.008 (IC 95% 0.004 a 0.012). AUC de grado ≥ 1: +0.012 (IC 95% 0.007 a 0.017). La sensibilidad del grado 1 no cambia;
las mejoras de los grados 2, 3 y 4 por separado no son concluyentes.

Contra el modelo tal como se usaba (clase más probable, 0.822), K0 ya da 0.825, pero la
regla de costo cuadrático baja la sensibilidad del grado 4 de 0.549 a 0.408.

### Diagnóstico de K2 (exploratorio, hecho después de ver el resultado)

`scripts/cls_fase1_diag.py`, `docs/registro/cls_fase1_diagnostico.json`.

- Las lesiones solas sí informan (QWK 0.519, AUC de grado ≥ 2 de 0.812), pero mucho menos
  que la red (0.952).
- El segmentador marca algo en el 58% de las fotos de grado 0, y MA solo en el 38% de las
  de grado 1 y el 49% de las de grado 2.
- Compatible con un segmentador poco confiable en EyePACS, que no vio al entrenar y no
  tiene máscaras para medirlo. No prueba que un segmentador mejor tampoco sirva.

### Límites

- K3 necesita los dos ojos del paciente.
- En EyePACS el grado de un ojo se parece mucho al del otro (QWK 0.851 entre etiquetas).
  Si quien etiquetó miró los dos ojos juntos, la ventaja de K3 puede ser mayor acá que en
  otros datos.
- Es validación cruzada sobre la misma val con que se eligió la época de la red, con una
  sola corrida de la red.

### Decisión

K1 y K2 no se adoptan. K3 es candidata y falta confirmarla con datos externos (**después no
se confirmó, ver sección 4**). Messidor-2
trae la lista de pares de ojos (`data/messidor/messidor-2.csv`), así que puede usarse;
APTOS no identifica pacientes y en DDR no se conoce esa relación. Messidor-2 ya fue
consultado con el modelo base. La prueba se haría una sola vez, con K0 y K3 ajustados en
toda la val de EyePACS y sin tocar nada después. Requiere autorización.

La fase 2 (entrenar la red con pérdida ordinal) no se recomienda con esta evidencia.

## 4. Segunda tanda (escrita el 2026-12-17 a las 14:30, antes de correrla)

Autorización del usuario: continuar con lo más conveniente, correr más experimentos y
registrar todo. Incluye consultar Messidor-2 una vez para K3. No incluye DDR *grading*,
que queda reservado, ni el test de segmentación.

**T3, promedio de espejos.** Los logits se promedian sobre 4 vistas (original, espejo
horizontal, vertical y ambos), sin reentrenar. Comparación: K3 con espejos contra K3 sin
espejos, en EyePACS val, con el mismo procedimiento de la fase 1. Se adopta si la
diferencia de QWK es positiva y su IC 95% no incluye el 0. K0 con espejos se informa aparte.

**Confirmación de K3 en Messidor-2.** Se corre después de decidir T3 y con todo congelado:
- K0 y K3 (con espejos solo si T3 se adoptó) se ajustan una vez en toda EyePACS val, con
  C = 1 y la regla de costo cuadrático. Nada se ajusta con Messidor-2.
- Primaria: diferencia de QWK de K3 menos K0, bootstrap pareado por par de ojos (2000
  réplicas). Se confirma si el IC 95% queda por encima de 0.
- Secundarias: AUC de grado ≥ 2, sensibilidad por grado, y lo mismo eligiendo la clase más
  probable.
- Si no se confirma, K3 no se adopta, aunque haya pasado en EyePACS.

**C768, entrada de mayor resolución.** K2 intentó recuperar el detalle perdido a 512 px con
otro modelo y no sirvió; acá se le da más resolución a la propia red.
- Dos corridas que parten de `best.pt` y siguen la misma receta corta: 3 épocas, tasa 5e-5
  con coseno, misma pérdida y mismos aumentos, semilla 42. Una a 512 px (control, para no
  atribuir a la resolución lo que aporte entrenar más) y otra a 768 px, o 640 si no entra
  en memoria.
- Se evalúa la última época, sin elegir. Procedimiento K0 de la fase 1 sobre cada una.
- Criterio: diferencia de QWK (mayor resolución menos control) con IC 95% por encima de 0.
  Es un filtro: con una sola semilla no alcanza para reemplazar el modelo final.

### Resultado de T3 (2026-12-17): se adopta en EyePACS val

Fuentes: `docs/registro/cls_T3_vs_K3.json` y `cls_K0tta_vs_K0.json`. La vista sin espejar
reproduce los logits guardados (diferencia máxima 0.0004).

| EyePACS val | Sin espejos | Con espejos | Diferencia (IC 95%) |
|---|---:|---:|---:|
| QWK de K3 (primaria) | 0.845 | 0.853 | +0.008 (0.002 a 0.014) |
| QWK de K0 | 0.825 | 0.838 | +0.013 (0.007 a 0.020) |
| AUC de grado ≥ 2, K3 | 0.960 | 0.962 | +0.002 (0.000 a 0.004) |

### Confirmación en Messidor-2 (2026-12-17): K3 no se confirma

Consulta única: `scripts/cls_confirma_messidor.py` se niega a correr si el informe ya existe.
Fuente: `docs/registro/cls_messidor2_K3.json`. 1744 fotos con grado, 874 pares de ojos.

| Messidor-2 | K0 con espejos | K3 con espejos | Diferencia (IC 95%) |
|---|---:|---:|---:|
| **QWK (primaria)** | **0.859** | **0.855** | **−0.004 (−0.014 a 0.006)** |
| AUC de grado ≥ 1 | 0.918 | 0.927 | +0.010 (0.004 a 0.015) |
| AUC de grado ≥ 2 | 0.973 | 0.975 | +0.002 (−0.001 a 0.006) |
| Sensibilidad grado 1 | 0.456 | 0.430 | −0.026 (−0.082 a 0.030) |
| Sensibilidad grado 2 | 0.784 | 0.813 | +0.029 (0.000 a 0.057) |
| Grado 2 predicho como 0 | 0.037 | 0.026 | −0.012 (−0.024 a −0.003) |
| Brier | 0.315 | 0.307 | −0.008 (−0.014 a −0.001) |

**Decisión, según la regla fijada: K3 no se adopta.** La mejora de QWK vista en EyePACS no se
repite. Lo que sí se repite es una mejora chica para separar ojos sanos de enfermos (AUC de
grado ≥ 1) y menos grados 2 predichos como 0; son secundarias, sin corrección por
comparaciones múltiples, y no alcanzan para adoptarla.

Los espejos tampoco dan una mejora de QWK concluyente en Messidor-2: +0.004 (−0.004 a 0.012)
en K0. Bajan el Brier (−0.007, IC −0.011 a −0.002).

**Sobre la regla de decisión (observación, no estaba planteada como hipótesis).** El QWK
depende mucho de cómo se elige el grado:

| Messidor-2, sin espejos ni segundo ojo | QWK | Sens. 1 | Sens. 2 | Sens. 3 | Sens. 4 |
|---|---:|---:|---:|---:|---:|
| Modelo tal como se usaba | 0.829 | 0.230 | 0.810 | 0.880 | 0.600 |
| K0, clase más probable | 0.826 | 0.104 | 0.893 | 0.440 | 0.543 |
| K0, costo cuadrático esperado | 0.855 | 0.422 | 0.787 | 0.707 | 0.371 |

La regla de costo cuadrático sube el QWK, pero detecta menos grados 3 y 4. Optimizar el QWK no
equivale a detectar mejor los casos graves. No se propone un cambio a partir de esta tabla:
Messidor-2 ya se usó y elegir la regla mirándola sería ajustar sobre el test. La diferencia
entre 0.829 y 0.855 no tiene IC.

### Resultado de C768 (2026-12-18): no pasa el filtro

Fuentes: `docs/registro/cls_C768_vs_C512.json` (primaria), `cls_C512_vs_K0.json` y
`cls_C768_vs_K0.json`; `scripts/finetune_res.py`, `scripts/run_c768.sh`. Las dos corridas
completaron 2961 pasos (3 épocas, 31 612 fotos) sin pérdidas no finitas. A 768 px hubo dos
avisos de memoria de la GPU al arrancar, sin error. Duración: 512 px de 23:28 a 01:09; 768 px
de 01:09 a 08:21, incluidos los logits de val. Procedimiento K0 de la fase 1 (sin espejos ni
segundo ojo), EyePACS val, IC 95% por paciente.

| EyePACS val | Original (K0) | Control 512 | 768 | 768 − control (IC 95%) |
|---|---:|---:|---:|---:|
| **QWK (primaria)** | 0.825 | 0.824 | 0.834 | **+0.010 (−0.001 a 0.022)** |
| AUC de grado ≥ 1 | 0.922 | 0.926 | 0.936 | +0.009 (0.003 a 0.016) |
| AUC de grado ≥ 2 | 0.952 | 0.954 | 0.959 | +0.005 (0.000 a 0.010) |
| AUC de grado ≥ 3 | 0.981 | 0.980 | 0.978 | −0.002 (−0.008 a 0.002) |
| AUC de grado ≥ 4 | 0.976 | 0.974 | 0.969 | −0.005 (−0.017 a 0.002) |
| Sensibilidad grado 1 | 0.328 | 0.336 | 0.373 | +0.037 (−0.020 a 0.094) |
| Sensibilidad grado 2 | 0.578 | 0.582 | 0.609 | +0.027 (−0.007 a 0.060) |
| Grado 2 predicho como 0 | 0.170 | 0.168 | 0.146 | −0.023 (−0.047 a −0.002) |
| Brier | 0.221 | 0.220 | 0.210 | −0.011 (−0.016 a −0.005) |

**Decisión, según el criterio fijado: C768 no pasa el filtro.** El IC del QWK toca el 0, así que
no se justifica gastar más semillas a 768 px ni reemplazar el modelo final.

Lectura:
- El control a 512 px queda igual al original (QWK −0.001, IC −0.008 a 0.006): seguir
  entrenando 3 épocas no cambia nada. Lo que mueva C768 se debe a la resolución.
- La resolución ayuda donde se esperaba: separa mejor los ojos sanos de los leves y moderados
  (AUC de grado ≥ 1 y ≥ 2), predice menos grados 2 como 0 y mejora la calibración (Brier). Son
  secundarias, sin corrección por comparaciones múltiples.
- En los grados graves (3 y 4) no mejora; la AUC de grado ≥ 4 baja un poco, sin ser concluyente.
- Costo: unas 4 veces más tiempo de entrenamiento (141 contra 33.5 min por época) y 2.25 veces
  más píxeles al predecir.
- Si en el futuro se entrena con más tiempo de GPU (por ejemplo, en el laboratorio), es la
  única dirección de clasificación de esta tanda que mostró señales en las métricas secundarias.

## 5. Cómo reproducir

```bash
python scripts/cls_lesion_features.py --csv data/splits/eyepacs_val.csv --img-dir data/eyepacs/train \
  --run seg_v2_r1_s42 --out checkpoints/cls_fusion/lesiones_eyepacs_val.csv
python scripts/cls_fusion_cv.py --lesiones checkpoints/cls_fusion/lesiones_eyepacs_val.csv \
  --out docs/registro/cls_fase1.json
python scripts/cls_fase1_diag.py
Z=checkpoints/cls_fusion/logits_tta_eyepacs_val.npz
python scripts/cls_logits_tta.py --checkpoint checkpoints/dat_tiny_512/best.pt \
  --lista data/splits/eyepacs_val.csv --img-dir data/processed/eyepacs_512 --out $Z
python scripts/cls_compare.py --a $Z:ojos --b $Z:ojos:tta --out docs/registro/cls_T3_vs_K3.json
python scripts/cls_compare.py --a $Z --b $Z:tta --out docs/registro/cls_K0tta_vs_K0.json
bash scripts/run_c768.sh  # corre antes el FROC de segmentación si falta
python scripts/cls_compare.py --a checkpoints/cls_c512_s42/logits_val.npz \
  --b checkpoints/cls_c768_s42/logits_val.npz --out docs/registro/cls_C768_vs_C512.json
python -m unittest tests.test_cls_fusion
```
