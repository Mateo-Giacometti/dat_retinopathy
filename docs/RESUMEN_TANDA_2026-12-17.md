# Resumen de la tanda del 17 y 18 de diciembre de 2026

Índice para auditar lo que se corrió sin supervisión. El detalle, con diseño escrito antes de
cada experimento, está en `docs/BITACORA_SEG_V2.md` (Enmienda 3) y
`docs/BITACORA_CLASIFICACION.md` (secciones 3 y 4). Nada está commiteado.

**No se usó:** DDR *grading* ni ningún conjunto nuevo. El test de segmentación se usó una sola
vez el 18/12, con autorización explícita y con el sistema y los umbrales ya fijados. Messidor-2 se
consultó una sola vez, para confirmar K3. **No se modificó** el modelo final de la tesis
(`checkpoints/dat_tiny_512/best.pt`) ni los modelos de segmentación ya entrenados.

## Segmentación

| Experimento | Datos | Resultado | Decisión |
|---|---|---|---|
| ENS: promediar modelos ya entrenados | val, 65 imágenes | 3 R1 + 3 E2: AUPR 0.631 contra 0.581 de R1 (+0.050, IC 97.5% 0.029 a 0.066) | El promedio pasa a candidato |
| CV: R1 contra E2, 5 particiones | 435 imágenes no vistas | E2 − R1 +0.055 (0.022 a 0.086); promedio − R1 +0.064 (0.043 a 0.083) | **E2 reemplaza a R1 como base** (regla fijada) |
| FROC del promedio | las mismas 435 | Sensibilidad +0.039 (0.030 a 0.047) sobre R1; MA +0.030 | Detecta más lesiones, MA incluidos |
| Exploratorio: promedio − E2 | las mismas 435 | AUPR +0.009 (−0.003 a 0.020); FROC +0.019 (0.008 a 0.026) | Sugerencia: el promedio como sistema |

**Sistema final (18/12, elegido por delegación del usuario):** promedio de R1 s42 y E2 s42,
con umbrales fijados en val (`checkpoints/seg_v2_sistema_r1e2/eval_val.json`; AUPR en val
0.620, optimista). E2 s42 queda como modelo único de referencia.

**Test (autorizado y corrido una vez, 18/12):** AUPR media del sistema 0.524 (IC 95% 0.476 a
0.562), contra 0.517 de E2 y 0.464 de R1. Sistema − R1 +0.060 (0.046 a 0.072); sistema − E2
+0.007 (−0.009 a 0.024). Confirma la CV. Límites: el test se consultó en v1, y una foto de IDRiD
pierde 0.5% de la HE del test en el recorte.

## Clasificación

| Experimento | Datos | Resultado | Decisión |
|---|---|---|---|
| Fase 1: K1 ordinal, K2 lesiones, K3 ambos ojos | EyePACS val | Solo K3 mejora (+0.020 QWK) | K3 a confirmar |
| T3: promediar vistas espejadas | EyePACS val | K3 +0.008 (0.002 a 0.014) | Adoptada en EyePACS |
| Confirmación de K3 | Messidor-2, consulta única | −0.004 (−0.014 a 0.006) | **K3 no se adopta** |
| C768: reentrenar a 768 px contra control a 512 | EyePACS val | QWK +0.010 (−0.001 a 0.022) | **No pasa el filtro** |

El modelo final de clasificación sigue siendo el mismo. C768 mejora AUC de grado ≥ 1 y ≥ 2,
la calibración y los grados 2 predichos como 0, sin mejorar los graves.

## Archivos nuevos de esta tanda

- Scripts: `ens_seg_v2.py`, `run_ens_seg_v2.sh`, `make_cv5_seg_v2.py`, `run_cv5_seg_v2.sh`,
  `compare_cv5_seg_v2.py`, `froc_ens_seg_v2.py`, `run_froc_ens.sh`, `cls_*.py`,
  `finetune_res.py`, `run_c768.sh`, `run_test_seg_v2.sh` (corrido una vez), `test_seg_v2_difs.py`; prueba `tests/test_cls_fusion.py`.
- Particiones: `configs/splits/cv5/`.
- Resultados: `docs/registro/` (`ENS_*`, `cv5_seg_v2.json`, `froc_cv5.json`, `froc_ENS.json`,
  `cls_*.json`).
- Pesos y predicciones: `checkpoints/seg_v2_{r1,e2}_cv*_s42/`, `checkpoints/seg_v2_mix_cv*/`,
  `checkpoints/seg_v2_ens_*`, `checkpoints/ens_froc_*`, `checkpoints/cls_c{512,768}_s42/`,
  `checkpoints/cls_fusion/`, `data/processed/eyepacs_768/` (3.3 GB). Quedan 9 GB libres.
- Modificados: `eval_seg_v2.py` (varios `--checkpoint` se promedian), `train_seg_v2.py` (opción `--fold`), `compare_seeds_seg_v2.py`
  (`--conjunto`), `froc_seg_v2.py` (`--b`), `src/seg_metrics.py` (cuantiles del bootstrap).

## Comprobaciones hechas

- Pruebas unitarias: 15 de 15 pasan.
- ENS con una sola corrida reproduce los histogramas originales; el FROC nuevo reproduce los
  conteos guardados de R1; los logits sin espejar reproducen los guardados (dif. máx. 0.0004).
- CV: sin fotos en común entre entrenamiento y evaluación en ninguna partición; las fotos del
  mismo ojo van juntas.
- Al agregar las comparaciones exploratorias, los resultados primarios quedaron idénticos.
- El evaluador con varios modelos reproduce exactamente a R1 s42 solo y al par de ENS.
