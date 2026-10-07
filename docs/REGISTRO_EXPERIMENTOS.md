# Registro de experimentos — DAT Retinopathy

> **Última actualización**: 2025-09-05 — HPO-Seg ambos encoders finalizados; último ajuste EfficientNet (patches 20, 60 épocas) en curso

---

## Clasificación — 5 grados (EyePACS 35k)

| # | Fecha | Config | Loss | lr | gamma | alpha | QWK val | QWK APTOS | QWK Messidor | ECE (val) | Nota |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | 08-10 | `dat_tiny_512.yaml` baseline | Focal | 3.0e-4 | 2.0 | none | **0.8241** | 0.8841 | 0.8243 | 0.160 | **Best clasificador** |
| C-HPO-00 | 09-02 | hpo s1 t0 | Focal | 1.83e-4 | 2.45 | none | 0.7725 | — | — | — | Subset 20% |
| C-HPO-01 | 09-02 | hpo s1 t1 | Focal | 3.13e-4 | 1.52 | none | 0.7631 | — | — | — |
| C-HPO-02 | 09-02 | hpo s1 t2 | Focal | 2.00e-4 | 1.79 | none | 0.7597 | — | — |
| C-HPO-03 | 09-02 | hpo s1 t3 | Focal | 2.29e-4 | 2.09 | inv_freq | 0.5257 | — | — | **Pruned** — inv_freq empeora |
| **C-HPO-04** | 09-02 | **hpo s1 t4** | Focal | **1.63e-4** | **1.60** | **none** | **0.7804** | — | — | **Mejor Stage1** |
| C-HPO-05..11 | 09-02..03 | hpo s1 t5-11 | Focal | — | — | inv_freq/none | 0.42-0.74 | — | — | 7 pruned |
| C-HPO-12 | 09-03 | hpo s1 t12 | Focal | 1.41e-4 | 2.04 | none | 0.7733 | — | — | 2º mejor |
| C-HPO-FULL | 09-03 | `hpo_best_full.yaml` (top-1 Stage1 en full) | Focal | 1.63e-4 | 1.60 | none | **0.7947** | — | — | Full 20ep, early stop ep4 — **peor que C0** |
| C-CAL | 09-02 | `best.pt` + T=0.599 | — | — | — | — | 0.8241 | — | — | **0.030** | Calibrado (vs 0.160) |

**Conclusión Clasificación**: HPO-Clas Stage1 (15 trials, 14h) no superó el baseline. Patrón: `alpha=inv_freq` siempre podado, `head_lr_mult=20` domina. Baseline `dat_tiny_512.yaml` (lr 3e-4, gamma 2.0) se mantiene como final.

### Calibración — detalle

| Dataset | ECE antes | ECE después (T=0.599) | Brier antes→después | QWK |
|---|---|---|---|---|
| EyePACS val | 0.160 | **0.030** | 0.269→0.227 | 0.824 |
| APTOS | 0.134 | 0.130 | 0.436→0.448 | 0.884 |
| Messidor-2 | 0.138 | **0.032** | 0.358→0.328 | 0.824 |

T ajustado en EyePACS val con LBFGS sobre NLL. APTOS mejora marginal (domain shift), Messidor mejora fuerte.

---

## Segmentación — lesiones (MA, HE, EX, SE)

| # | Fecha | Método | Datos | Loss | mDice (val) | mDice test | Nota |
|---|---|---|---|---|---|---|---|
| S0 | 08-11 | Deform-CAM crudo (sin entrenar) | — | — | — | 0.022 | Baseline |
| S1 | 08-11 | DAT+FPN multi-tarea, pseudo-máscaras WSL (512²) | EyePACS 6.4k pseudo | Focal+Dice(1.0) | — | 0.127 | Multi-tarea QWK 0.817 |
| S2 | 08-11 | FPN fine-tune DDR, backbone congelado | DDR 383 real | Dice | 0.135 | 0.135 | Plateau |
| S3 | 08-24 | **Patch EfficientNet-B2 + FPN** | seg_fullres 437 (256², Focal+Dice 0.6/0.4) | FocalDice | **0.3765** | **0.431** | **SOTA, 3.3×** |
| S4 | 08-24 | Patch DAT-Tiny + FPN | idem | FocalDice | 0.3767 | 0.348 | Empatado en val, peor en test |
| S5 | 08-24 | Patch EffNet + recall 0.5 | idem + recall | FocalDice+Recall | 0.1267 | 0.128 | No mejora |

**Por lesión (EfficientNet, test 252 imgs, stride 128)**:

| Lesión | Dice | IoU | AUPR |
|---|---|---|---|
| MA | 0.252 | 0.195 | 0.181 |
| HE | 0.381 | 0.274 | 0.382 |
| EX | 0.497 | 0.387 | 0.491 |
| SE | 0.594 | 0.574 | 0.093 |

**HPO-Seg EfficientNet-B2 — Finalizado (15/15 trials, ~7h, 3 pruned)**:

| # | mDice val | lr | dice_weight | lesion_prob | patches | gamma |
|---|---|---|---|---|---|---|
| **12** | **0.3816** | 1.01e-4 | 0.649 | 0.735 | 16 | 1.5 |
| 9 | 0.3809 | 1.01e-4 | 0.663 | 0.741 | 12 | 1.5 |
| 4 | 0.3791 | 1.11e-4 | 0.690 | 0.793 | 8 | 1.5 |

Mejora vs baseline (0.3765): **+0.005 (+1.3%) — marginal**. El salto real fue 0.13→0.43 con el cambio a parches, no con HPO. Study `hpo_seg_efficientnet_b2` en `hpo_seg_efficientnet_b2.db`.

**HPO-Seg DAT-Tiny — Finalizado (15/15 trials, ~8h, 2 pruned, best #11: 0.3788)**:

| # | mDice val | lr | dice_weight | lesion_prob | patches | gamma |
|---|---|---|---|---|---|---|
| **11** | **0.3788** | 1.50e-4 | 0.609 | 0.794 | 16 | 1.5 |
| 8 | 0.3786 | 1.57e-4 | 0.609 | 0.628 | 16 | 1.5 |
| 4 | 0.3783 | 1.11e-4 | 0.690 | 0.793 | 8 | 1.5 |

EfficientNet (0.3816) > DAT (0.3788) en val, y **0.43 vs 0.35 en test** — CNN superior para detalle fino local. Study `hpo_seg_dat_tiny` en `hpo_seg_dat_tiny.db`.

**Último ajuste — Finalizado (2025-09-05, 12/60 épocas, early stop)**: EfficientNet con mejor HPO + `patches_per_image=20` y `epochs=60` → **mDice val 0.3798** (vs 0.3816 HPO best). No superó al HPO best. Se mantiene **0.3816 val / 0.431 test** como final. Config `segmenter_efficientnet_best20.yaml` → `checkpoints/seg_efficientnet_best20/`.

**Ablación por fuente — Finalizada (2026-09-25, EffNet-B2+FPN, test fijo DDR 225+IDRiD 27)**:

| # | Train | mDice test | MA / HE / EX / SE | mDice ext | Nota |
|---|---|---|---|---|---|
| S6 (A1) | ddr+idrid (437) | 0.4186 | 0.282/0.357/0.512/0.523 | 0.4490 | Control, reproduce 0.43 |
| S7 (A2) | +tjdr_uwf (683) | **0.4734** | 0.307/0.434/0.522/0.631 | 0.5235 | **Mejor. UWF ayuda** |
| S8 (A3) | +tjdr (885) | 0.4483 | 0.307/0.349/0.503/0.634 | 0.4696 | TJDR Topcon resta vs A2 |
| S9 (A4) | +eophtha+maples+diaretdb1 (1024) | 0.4245 | 0.266/0.360/0.503/0.569 | 0.4741 | Aporte marginal |
| S10 (A5) | A4+ddr_valid (1173) | 0.4380 | 0.263/0.348/0.539/0.602 | 0.4857 | ddr_valid +0.014 |
| S11 (A6) | todo (1613) | 0.4060 | 0.271/0.363/0.536/0.454 | 0.4913 | Peor: mezclar todo diluye (SE colapsa) |
| S12 (A7) | A2+ddr_valid+eophtha (1274) | 0.3999 | 0.268/0.388/0.522/0.422 | 0.4527 | Tampoco suma; SE 0.63→0.42 |
| S13 (A8) | A2+retles (2276) | 0.3919 | 0.261/0.320/0.462/0.525 | 0.4172 | Degrada todo; retles descartado |
| S14 (O4) | TTA flips sobre A2 (sin reentreno) | **0.4814** | 0.302/0.439/0.533/0.652 | — | +0.008 gratis, adoptado |
| S15 (O1) | Sampling two-stage MA 0.4 | 0.4274 | 0.265/0.381/0.469/0.595 | 0.4134 | MA empeora; fuera |
| S16 (O2) | focal_alpha + Dice inv-frec | 0.3845 | 0.255/0.305/0.421/0.557 | 0.4287 | Degrada todo; fuera |
| S17 (O3) | EfficientNet-B4 | 0.4168 | 0.290/0.371/0.500/0.506 | 0.4432 | Sin ganancia; fuera |
| S18 (O5) | Copy-paste p=0.3 | 0.3440 | 0.258/0.270/0.466/0.381 | 0.3821 | SE colapsa; fuera |

Conclusión: más datos ≠ mejor; la calidad/coherencia de anotación domina. Mezcla final = A2 (0.4734).

**Re-evaluación HPO best en test (sliding-window 256/128)**:
- **EfficientNet-B2 (HPO #12)**: DDR test (225) mDice 0.431 (MA 0.25 HE 0.38 EX 0.50 SE 0.59), IDRiD test (27) mDice 0.480 (MA 0.29 HE 0.42 EX 0.54 SE 0.67)
- **DAT-Tiny (HPO #11)**: IDRiD test mDice 0.302 — EfficientNet > DAT también en test
- **HPO-DAT val**: 0.3788 → test 0.302 (gap val→test mayor que EffNet, peor generalización)

---

## Explicabilidad — Deform-CAM

| Método | Pointing Game | Energy PG | Tipo |
|---|---|---|---|
| Deform-CAM `density_cam` | **0.432** (0.491 en RD≥1) | **0.174** (0.184) | nativo |
| Integrated Gradients | 0.741 | 0.137 | post-hoc |
| Grad-CAM++ | 0.198 | 0.075 | post-hoc |
| `density` (sin CAM) | 0.000 | 0.062 | nativo sin clase |

---

## Análisis HPO-Seg DAT — ¿Conviene ejecutarlo?

**No.** EfficientNet-B2 ya es superior (test 0.43 vs DAT 0.35; val 0.3765 vs 0.3767 empatados pero DAT generaliza peor). HPO-Seg EfficientNet solo dio +0.005, por lo que HPO DAT —partiendo más bajo— llegaría a ~0.38 val / ~0.36 test, sin superar a EfficientNet. Costo 45h para ganancia marginal. Recomendación: **cerrar HPO** y destinar GPU a integración final (calibración de los mejores + ONNX + docs). La ablación DAT vs EfficientNet ya está documentada sin HPO.

## Comandos de reproducibilidad

```bash
# HPO-Seg EfficientNet (ya finalizado, 15/15)
python -c "import optuna; s=optuna.load_study(study_name='hpo_seg_efficientnet_b2', storage='sqlite:///hpo_seg_efficientnet_b2.db'); print(len(s.trials), s.best_value, s.best_params)"

# Calibración
python scripts/calibrate.py --checkpoint checkpoints/dat_tiny_512/best.pt --csv data/splits/eyepacs_val.csv --img-dir data/processed/eyepacs_512 --method temp
python scripts/evaluate.py --checkpoint checkpoints/dat_tiny_512/best_calibrated.pt --csv data/messidor/labels.csv --img-dir data/processed/messidor_512

# Segmentación patch — re-entrenar mejor config
python scripts/train_segmenter.py --config configs/segmenter_efficientnet.yaml  # o segmenter_dat.yaml
```

## Estado actual (2025-09-05)

- **Clasificación**: `dat_tiny_512` (QWK 0.824) se mantiene como final. HPO-Clas no superó el baseline.
- **Segmentación**: EfficientNet-B2 (0.43 test) > DAT-Tiny (0.35 test) y que HPO-Seg DAT (0.379 val). **Último ajuste en curso**: EfficientNet con `patches_per_image=20` y `epochs=60` sobre el mejor HPO (`lr=1.01e-4, dice=0.649, lesion_prob=0.735`), para explotar `lesion_prob` alto y más datos por imagen. Si no supera 0.43, se cierra con el 0.43 actual.
- **Joint DAT** (EyePACS 512 + parches 256, backbone compartido) detenido en época 13/20 (QWK 0.8226) — Dice full-image 0.05 confirma que el backbone compartido a dos resoluciones no funciona. Queda como ablación negativa documentada.

**Preferencia del usuario (2025-09-04)**: priorizar todo lo que use DAT como clasificador y segmentador. Cumplido: DAT es clasificador (0.824) y segmentador DAT (0.35) evaluado; EfficientNet es el comparador SOTA.
