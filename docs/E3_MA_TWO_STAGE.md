# E3 — MA two-stage

## Objetivo

Mejorar la clase MA del segmentador final (HR-FPN 512 + TTA + thresholds;
mDice test 0.5059, MA test 0.336) con una segunda etapa sobre candidatos,
sin tocar test durante el desarrollo.

## Protocolo

- Base: `checkpoints/seg_hrfpn_512/best.pt`.
- Train: 581 imágenes (`seg_fullres_train.csv` menos `seg_fullres_val.csv`).
- Val: 102 imágenes (`seg_fullres_val.csv`).
- Test fijo: 252 imágenes (DDR 225 + IDRiD 27); se evalúa una sola vez.
- Tuning exclusivamente en val; test no participa en candidatos, umbrales ni
  early stopping.
- Candidatos de train con HR-FPN sin TTA; val/test con TTA (mismo régimen que
  el base final).

## E3.0 — Diagnóstico de candidatos

Se cacheó el mapa MA de val con TTA (`checkpoints/ma_stage2/cache/val`) y se
barrió el umbral de componentes conexas:

| Umbral | Recall micro | Recall media/img | Precisión media/img | Candidatos/img |
|---:|---:|---:|---:|---:|
| 1e-9 | 0.952 | 0.975 | 0.015 | 698 |
| 1e-8 | 0.952 | 0.975 | 0.015 | 698 |
| 1e-7 | 0.900 | 0.941 | 0.032 | 283 |
| 1e-6 | 0.762 | 0.819 | 0.135 | 52 |
| 1e-5 | 0.603 | 0.680 | 0.339 | 22 |
| 1e-4 | 0.528 | 0.604 | 0.459 | 15 |

Decisión: **umbral de candidatos 1e-7**. Es el punto que cumple el gate de
recall (≥0.90 micro; 0.94 media/imagen) sin el costo extremo de 1e-9/1e-8
(~700 candidatos/imagen). La precisión baja (3.2%) es esperable y es
exactamente lo que debe resolver la etapa 2.

Gate E3.0: **aprobado con reserva**. El base todavía no ve ~10% de las
lesiones MA; la etapa 2 no puede recuperar esas lesiones, solo filtrar
candidatos y recuperar las que sí tienen probabilidad baja.

## E3.1 — Clasificador de candidatos

- Parches 128×128 centrados en el máximo de probabilidad de cada componente.
- Etiqueta positiva si el parche contiene al menos un píxel MA GT.
- Train: todos los positivos + hasta 200 negativos por imagen.
- Val: misma extracción, solo para umbral/validación.
- Modelo: EfficientNet-B0 pretrained, 1 logit, BCE con `pos_weight`.
- Augment: flips, rot90, brillo/contraste.
- Selección por AP de validación (no test).

### Resultados

- Train: 581 imágenes, 114.200 candidatos (26.540 positivos / 87.660 negativos).
- Clasificador: EfficientNet-B0, AP val **0.795**, AUC **0.924**, F1 0.727
  (epoch 6, early stop en 11).
- Tuning val (base MA Dice 0.5073 con umbral 0.1):
  - mejor aditivo: **0.5001** (clf 0.60, pixel 0.05) → no mejora;
  - umbral alto clf 0.95: **0.5081** → +0.0008, despreciable;
  - gate puro (base_thr 0): **0.5122** → +0.005, pero sin margen robusto.
- Gate E3.1: **FAIL**. No se evalúa test para no seleccionar sobre test.

## E3.2 — Refiner de candidatos

- Train: mismos 114.200 parches, máscaras MA 128×128.
- Modelo: EfficientNet-B0 + FPN binario (64 canales), FocalDice.
- Val patch: posD **0.530**, microD **0.463**, emptyFP 10.6 px.
- Tuning full-image val (reemplazo/blending en crops de candidatos):
  - base 0.5073; mejor refiner **0.5001** (clf 0.7, alpha 0.3, thr 0.5).
- Gate E3.2: **FAIL**. Tampoco se evalúa test.

## Conclusión

El two-stage no supera el umbral MA ajustado del base en validación. El cuello
no es solo filtrar falsos positivos: los candidatos de baja probabilidad no
mejoran la máscara final y el refiner de parches no generaliza lo suficiente al
full-image. Se conserva **HR-FPN 512 + TTA + thresholds** (test 0.5059).
El test fijo no se volvió a usar para elegir entre variantes; los resultados
negativos quedan documentados.

## Referencias

- `scripts/ma_candidates.py`: E3.0.
- `scripts/cache_ma_probs.py`: cache MA val.
- `scripts/e3_candidate_sweep.py`: barrido de umbral.
- `scripts/prepare_ma_candidates.py`: parches de candidatos.
- `scripts/train_ma_classifier.py`: etapa 2.
- `scripts/eval_ma_twostage.py`: tuning val + test.
