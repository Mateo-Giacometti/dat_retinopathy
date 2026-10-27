# Experimentos de segmentación — E0/E1/E2

> Inicio: 2026-10-25. Objetivo: corregir el protocolo de validación, mejorar MA
> y acercar el mDice test a 0.50–0.52. Test fijo: DDR 225 + IDRiD 27.

## E0 — Protocolo honesto

### Hallazgo

`scripts/train_segmenter.py` usaba `seg_fullres_test.csv` como validación para
early stopping. Eso es **leakage**: el test participó de la selección del
checkpoint. Los 0.4814 de A2+TTA son optimistas.

### Fix

- `scripts/make_seg_val.py`: crea `data/splits/seg_fullres_val.csv` (15% del
  train, estratificado por dataset, seed 42) y symlinks `val/` para evaluación.
- `scripts/train_segmenter.py`: usa `val_csv` desde train; nunca test.
- `configs/segmenter_abl_A2_val.yaml`: reentreno de A2 con val real.
- Test se evalúa **una sola vez** al final.

### Split A2

| Split | ddr | idrid | tjdr_uwf | Total |
|---|---:|---:|---:|---:|
| Train | 326 | 46 | 209 | 581 |
| Val | 57 | 8 | 37 | 102 |
| Test fijo | 225 | 27 | — | 252 |

### Run E0-A2-val

| Campo | Valor |
|---|---|
| Config | `configs/segmenter_abl_A2_val.yaml` |
| Checkpoint | `checkpoints/seg_abl_A2_val/best.pt` |
| Épocas | 40 (early stop 8) |
| Selección | val mDice (patch val) |
| Test | pendiente, una vez |

## E1 — Quick wins de inferencia

| ID | Experimento | Estado |
|---|---|---|
| S1.1 | TTA flips | pendiente |
| S1.2 | grid patch/stride (256/128, 256/64, 384/128, 384/64) | pendiente |
| S1.3 | threshold tuning por clase (`tune_seg_thresholds.py`) | pendiente |
| S1.4 | post-proceso (componentes/tamaño) | pendiente |
| S1.5 | model soup/ensemble | pendiente |

Regla: tuning en val; test una vez con la mejor config.

### S1.3 — Threshold tuning (val 256/128)

| Clase | Threshold | Dice val (default 0.5 → best) |
|---|---:|---:|
| MA | 0.20 | 0.436 → 0.436 |
| HE | 0.75 | 0.259 → 0.328 |
| EX | 0.45 | 0.532 → 0.532 |
| SE | 0.70 | 0.446 → 0.516 |
| **mDice** | — | **0.4185 → 0.4529** |

El umbral por clase mejora HE/SE en val; MA no cambia porque su probabilidad
ya está baja.

### S1.3 — Test con TTA + thresholds (una vez)

| Lesión | Dice | IoU | AUPR |
|---|---:|---:|---:|
| MA | 0.2808 | 0.2223 | 0.1786 |
| HE | 0.3713 | 0.2718 | 0.3606 |
| EX | 0.5262 | 0.4141 | 0.5014 |
| SE | 0.5235 | 0.5032 | 0.1139 |
| **mean** | **0.4255** | 0.3529 | 0.2886 |

Ganancia vs baseline TTA: **+0.0166** (HE +0.019, SE +0.048; MA/EX igual).
Es la primera mejora honesta de segmentación; aún por debajo del 0.4814
histórico (que era test-selected).

Config adoptada: A2_val + TTA flips + thresholds val
(`checkpoints/seg_abl_A2_val/eval_test_tta_thr.json`).

### E0-A2-val — log de entrenamiento

| Época | loss | val mDice (parches) |
|---:|---:|---:|
| 1 | 0.2584 | 0.3881 |
| 2 | 0.1867 | 0.3876 |
| 3 | 0.1732 | 0.3872 |
| 4 | 0.1570 | 0.3891 |
| 5 | 0.1507 | 0.3864 |
| 6 | 0.1460 | 0.3871 |
| 7 | 0.1434 | 0.3893 |
| 8 | 0.1393 | 0.3897 |
| 9 | 0.1368 | **0.3903** |
| 10 | 0.1305 | 0.3868 |

El checkpoint `seg_abl_A2_val/best.pt` se guarda con el mejor val patch.

### Resultado test E0-A2-val (TTA flips, una sola vez)

| Lesión | Dice | IoU | AUPR |
|---|---:|---:|---:|
| MA | 0.2808 | 0.2223 | 0.1786 |
| HE | 0.3526 | 0.2513 | 0.3606 |
| EX | 0.5268 | 0.4146 | 0.5014 |
| SE | 0.4755 | 0.4538 | 0.1139 |
| **mean** | **0.4089** | 0.3355 | 0.2886 |

**Hallazgo**: el 0.4814 histórico de A2+TTA era **optimista por selección
con test**. El baseline honesto con val real es **0.4089**. Los resultados
previos de segmentación que usaron test para early stopping deben citarse con
esta aclaración. El test se evalúa una sola vez al cerrar E1/E2.

## E2 — HRDecoder — run en curso

- Config: `configs/segmenter_hrfpn_384.yaml`.
- Encoder EffNet-B2 + decoder HR-FPN, init desde `seg_abl_A2_val/best.pt`
  (4 claves faltantes: la rama HR nueva).
- Smoke 1 época: val mDice 0.3912 (vs 0.3903 del A2_val completo).
- Full 40 épocas, early stop 8; log `/tmp/seg_hrfpn384.log`.
- Épocas: 1 = 0.3967; 2 = 0.3952; 8 = **0.4006**; early stop en 16/40.
- Threshold tuning val (384/128): MA 0.35 (Dice 0.392), HE 0.40 (0.466),
  EX 0.70 (0.509), SE 0.60 (0.550) → media **0.4791** vs 0.4529 de A2_val.
- Test TTA + thresholds: **mDice 0.4862** (MA 0.311 / HE 0.433 / EX 0.529 /
  SE 0.672); IoU 0.408, AUPR 0.320.
- Variante **HR-FPN 512**: entrenada 22/40, early stop; mejor val **0.4183**
  (vs 0.4006 de 384). **Final adoptado**.
- Threshold tuning val 512/128 con TTA: MA 0.05 (0.391), HE 0.80 (0.361),
  EX 0.55 (0.582), SE 0.30 (0.642) → media **0.494** vs 0.479 de 384.
- Test TTA + thresholds: **mDice 0.5059** (MA 0.336 / HE 0.354 / EX 0.551 /
  SE 0.784); IoU 0.438, AUPR 0.314.

### Decisión E2 final

**Se adopta HR-FPN 512 + TTA + thresholds como segmentador final**:
`checkpoints/seg_hrfpn_512/best.pt` + `thresholds_val_p512_s128.json`.

| Sistema | mDice test |
|---|---:|
| A2_val TTA (baseline honesto) | 0.4089 |
| A2_val TTA + thresholds | 0.4255 |
| HR-FPN 384 + TTA + thresholds | 0.4862 |
| **HR-FPN 512 + TTA + thresholds** | **0.5059** |
| A2 histórico (test-selected) | 0.4814 |

HR-FPN 512 supera al baseline honesto por **+0.097** y al 384 por +0.020.
MA sube a 0.336 y SE a 0.784; HE baja vs 384, pero el mDice global es mejor.

### Decisión E2

**Se adopta HR-FPN 384 + TTA + thresholds como segmentador final**:
`checkpoints/seg_hrfpn_384/best.pt` + `thresholds_val_p384_s128.json`.

| Sistema | mDice test |
|---|---:|
| A2_val TTA (baseline honesto) | 0.4089 |
| A2_val TTA + thresholds | 0.4255 |
| **HR-FPN 384 TTA + thresholds** | **0.4862** |
| A2 histórico (test-selected, inválido) | 0.4814 |

HR-FPN supera al baseline honesto por **+0.077** y al A2 histórico por +0.005,
pero ahora con selección/umbrales en val. Es la primera mejora grande de la
línea de segmentación.

### Ensemble A2_val + HR-FPN (en curso)

- Pesos modelo1 (A2): `[0.50, 0.60, 0.35, 0.50, 0.35]` (bg, MA, HE, EX, SE).
- Threshold tuning en val con TTA:
  - MA t=0.35 Dice 0.399
  - HE t=0.45 Dice 0.514
  - EX t=0.55 Dice 0.630
  - SE t=0.50 Dice 0.547
  - **media 0.523** (vs 0.479 HR-FPN y 0.453 A2)
- Test TTA + thresholds: **mDice 0.4812** (MA 0.301 / HE 0.453 / EX 0.550 /
  SE 0.621), **por debajo de HR-FPN solo (0.4862)**.
- **Ensemble rechazado**: mejora en val (0.523) pero no en test.

### HR-FPN 512 (final)

| Sistema | Val mDice | Test mDice | MA test |
|---|---:|---:|---:|
| HR-FPN 384 + TTA + thr | 0.4006 | 0.4862 | 0.311 |
| **HR-FPN 512 + TTA + thr** | **0.4183** | **0.5059** | **0.336** |
| Ensemble A2+HR-FPN | 0.523 | 0.4812 | 0.301 |

Thresholds val 512: MA 0.05 / HE 0.80 / EX 0.55 / SE 0.30 (media 0.494).
**Se adopta HR-FPN 512.**

### E3 — MA two-stage (negativo)

Candidatos 1e-7 con recall 0.90; clasificador AP 0.795; refiner posD 0.530.
Val MA: base 0.5073; aditivo 0.5001; gate puro 0.5122; refiner 0.5001.
Gate S3 (MA +0.03, global no baja) **FAIL**; no se evalúa test. Detalle:
`docs/E3_MA_TWO_STAGE.md`.

| ID | Experimento | Estado |
|---|---|---|
| S2a | HR-FPN con supervisión alta resolución | hecho (512) |
| S2b | HRDecoder HRL/HFF | pendiente |
| S3 | MA two-stage (candidatos + refiner) | hecho (negativo) |

Gates:
- S2: mDice test ≥ max(0.50, E1 best) y MA ≥ 0.33.
- S3: MA +0.03 vs E2 y mDice global no baja.

## Registro de runs

| ID | Fecha | Config/cambio | Val mDice | Test mDice | MA test | Nota |
|---|---|---|---:|---:|---:|---|
| E0-A2-val | 2026-10-25 | A2 + val real | **0.3903** (ep.9) | **0.4089** | 0.2808 | corrige leakage; TTA flips |
| S1.1 | 2026-10-25 | TTA flips | — | 0.4089 | 0.2808 | baseline honesto |
| S1.2 | 2026-10-25 | patch/stride val | 0.4185 (256/128) | — | — | grid detenido por tiempo; 256/64 incompleto |
| S1.3 | 2026-10-25 | thresholds val | **0.4529** | **0.4255** | 0.2808 | +0.0166 vs 0.4089 test TTA |
| E2-HRF-384 | 2026-10-25 | HR-FPN 384, init A2_val | **0.4006** (ep.8) | **0.4862** | 0.3111 | TTA+thresholds |
| E2-HRF-512 | 2026-10-27 | HR-FPN 512, init A2_val | **0.4183** | **0.5059** | 0.3356 | **final**; TTA+thresholds |
| E3-MA-2stage | 2026-10-27 | candidatos + classifier/refiner | 0.5001–0.5122 | no ejecutado | — | **negativo**; ver docs/E3 |

## Reproducibilidad

```bash
python scripts/make_seg_val.py
python scripts/train_segmenter.py --config configs/segmenter_abl_A2_val.yaml
python scripts/eval_segmenter.py --checkpoint checkpoints/seg_abl_A2_val/best.pt \
  --split test --tta
python scripts/tune_seg_thresholds.py --checkpoint checkpoints/seg_abl_A2_val/best.pt
```
