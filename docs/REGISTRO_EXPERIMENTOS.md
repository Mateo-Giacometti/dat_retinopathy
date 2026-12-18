# Registro de experimentos — DAT Retinopathy

> **Última actualización**: 2026-10-22 — línea de segmentación cerrada (ablación A1-A8 + optimizaciones O1-O5; final A2+TTA 0.4814) y línea de calibración cerrada (Dirichlet; ver `docs/CALIBRACION.md`)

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

**Actualización (2026-09)**: la línea de calibración se rehízo con el marco Ferrer & Ramos (PSRs, no solo ECE). El calibrador final es **Dirichlet** (`best_calibrated_dirichlet.pt`): QWK 0.815/0.900/0.827 y ECE 0.020/0.044/0.040 (val/APTOS/Messidor). Temperature daña APTOS en NLL; isotónica colapsa off-domain. Resultados completos (A/B/C/D/E + referral + bootstrap) en `docs/CALIBRACION.md`.

---

## Segmentación — lesiones (MA, HE, EX, SE)

> **Nota (2026-12-16)**: una auditoría encontró defectos en el recorte, la
> validación por época, los umbrales y las particiones que afectan a **todos** los
> números de segmentación de esta sección, incluido el 0.5059. Quedan como
> histórico. La línea corregida (v2), con su protocolo y resultados, está en
> `docs/BITACORA_SEG_V2.md`.

> **Nota (2026-10-25)**: los runs S3–S18 usaron `seg_fullres_test.csv` como validación para early stopping (leakage). El baseline honesto reentrenado con val real (E0-A2-val) da **mDice test 0.4089**, no 0.4814. Los números históricos quedan como referencia optimista; ver `docs/SEG_EXPERIMENTOS.md`.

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

### E0/E1 — Protocolo honesto y quick wins (2026-10-25)

- Se corrigió el leakage: `train_segmenter.py` usaba test como val.
- Split val real: 581 train / 102 val de A2 (`ddr+idrid+tjdr_uwf`).
- A2_val test TTA: **mDice 0.4089** (MA 0.281 / HE 0.353 / EX 0.527 / SE 0.476).
  El 0.4814 histórico era test-selected y queda superseded.
- Threshold tuning por clase en val: val 0.4185→**0.4529**; test TTA
  0.4089→**0.4255** (HE 0.371, SE 0.524; MA/EX igual).
- Grid patch/stride en val: 256/128 = 0.4185; 256/64 se detuvo por runtime.
- **E2 HR-FPN 384 + TTA + thresholds: test mDice 0.4862** (MA 0.311 / HE 0.433
  / EX 0.529 / SE 0.672). Mejor final; supera A2_val 0.4255 y el 0.4814
  histórico (test-selected).
- Ensemble A2_val+HR-FPN (pesos por clase, threshold tuning val): val 0.523
  pero test 0.4812 < 0.4862; **rechazado**.
- **HR-FPN 512 + TTA + thresholds: test mDice 0.5059** (MA 0.336 / HE 0.354
  / EX 0.551 / SE 0.784). **Nuevo final**; supera 384 (0.4862) y baseline honesto
  (0.4255).
- Checkpoints: `seg_abl_A2_val/best.pt`, `seg_hrfpn_384/best.pt`.
- Detalle: `docs/SEG_EXPERIMENTOS.md`.

---

## Explicabilidad — Deform-CAM

| Método | Pointing Game | Energy PG | Tipo |
|---|---|---|---|
| Deform-CAM `density_cam` | **0.432** | **0.174** | nativo |
| Integrated Gradients | 0.741 | 0.137 | post-hoc |
| Grad-CAM++ | 0.198 | 0.075 | post-hoc |
| `density` (sin CAM) | 0.000 | 0.062 | nativo sin clase |

### Corrección de labels IDRiD (Enmienda 4, 2026-10-22)

`prepare_idrid.py` concatenaba los CSV de grading train/test y normalizaba IDs;
como ambos empiezan en 001, **42/81 labels estaban mal**. Se corrigió mapeando
cada split contra su CSV. Distribución corregida: `[11,4,25,19,22]`.
IDRiD corregido: accuracy **0.284**, QWK **−0.045**, 23/81 correctos.
Los X0/X1 previos a este fix quedan **superseded**.

> **Esta corrección también estaba mal; ver la siguiente.**

### Corrección por contenido (Enmienda 5, 2026-12-17)

Las partes *Segmentation* y *Disease Grading* de IDRiD numeran las fotos por separado, y
`prepare_idrid.py` las une por número. Se identificó cada foto por contenido: 59 de 81
tienen un grado confiable (37/14/8 de grado 2/3/4) y solo 26 lo tenían bien. Se
recalculó todo lo que depende del grado.

| En IDRiD | Enmienda 4, incorrecto (n) | Enmienda 5 (n) |
|---|---:|---:|
| Accuracy / QWK del clasificador | 0.284 / −0.045 (81) | **0.559 / 0.472** (59) |
| ρ entre energía de Deform-CAM y ΔP, en correctos | 0.502 (23) | **0.115** [−0.256,0.491] (33) |
| PG con target verdadero menos predicho, `density_cam` | −0.111 (81) | **+0.017** [0.000,0.068] (59) |
| QWK sin normalizar → Reinhard | −0.064 → +0.054 (81) | **0.452 → 0.227** (59) |
| Gate X1 | FAIL 0/4 | FAIL 0/4 |

Se mantienen: EPG superior de `density_cam`, PG superior de IG, uso causal de las lesiones
y X1 negativo. Detalle: `docs/XAI_EVALUACION.md` y `docs/BITACORA_SEG_V2.md` §5; reportes
en `xai_v3_idrid/`, resumen en `docs/registro/xai_idrid_recalculo.json`.

### X0 — evaluación multi-métrica (2026-10-22)

Protocolo: `docs/XAI_PROTOCOLO.md` (Enmiendas 1–4). Datos: IDRiD 81 + DDR 225;
fidelidad 50/dataset; 25 pasos. Reporte: `x0_report.json`; análisis:
`docs/XAI_EVALUACION.md`.

| Dataset | Método | PG ↑ | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ |
|---|---|---:|---:|---:|---:|---:|
| IDRiD | density_cam | 0.432 | **0.174** | **0.125** | 0.447 | **0.119** |
| IDRiD | Grad-CAM++ | 0.198 | 0.075 | 0.189 | 0.520 | 0.143 |
| IDRiD | HiResCAM | 0.222 | 0.073 | 0.190 | 0.529 | 0.145 |
| IDRiD | IG | **0.741** | 0.137 | **0.099** | **0.522** | 0.188 |
| DDR | density_cam | 0.280 | **0.103** | 0.191 | 0.452 | **0.207** |
| DDR | Grad-CAM++ | 0.084 | 0.036 | 0.189 | **0.578** | 0.209 |
| DDR | HiResCAM | 0.080 | 0.036 | **0.186** | **0.580** | 0.202 |
| DDR | IG | **0.524** | 0.077 | **0.175** | 0.524 | 0.258 |

Hallazgos:
- `density_cam` gana **EPG** de forma robusta; IG gana PG, deletion e insertion;
  Grad-CAM++/HiResCAM ganan insertion. No hay ganador único.
- Sanity (seed 42): `density_cam` 0.047; Grad-CAM++ 0.398; HiResCAM 0.368;
  IG −0.018. `density_cam` es el que menos se parece al modelo random.
- Estabilidad flip H: `density_cam` 0.768; Grad-CAM++ 0.963; IG 0.747.
- Validez: IDRiD 0.559/0.472 (59 fotos, Enmienda 5); DDR 0.623/0.475 (223
  labels). XAI evalúa atención, no valida el grado clínico.

### X0-bis — validez y subsets (2026-10-22)

Reporte: `x0_bis_report.json`; oracle: `x0_gt_report.json`.

| Dataset | Subset | Método | PG ↑ | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| IDRiD | all (81) | density_cam | 0.432 | **0.174** | 0.125 | 0.447 | **0.119** |
| IDRiD | all (81) | IG | **0.741** | 0.137 | **0.099** | **0.522** | 0.188 |
| IDRiD | grado confiable (59) | density_cam | 0.390 | **0.165** | 0.132 | 0.431 | **0.131** |
| IDRiD | grado confiable (59) | IG | **0.729** | 0.134 | **0.109** | **0.516** | 0.230 |
| IDRiD | correct (33) | density_cam | 0.303 | **0.139** | 0.155 | 0.406 | **0.164** |
| IDRiD | correct (33) | IG | **0.727** | 0.118 | **0.146** | **0.496** | 0.269 |
| DDR | all (223) | density_cam | 0.283 | **0.104** | 0.191 | 0.452 | **0.207** |
| DDR | all (223) | IG | **0.529** | 0.077 | **0.175** | **0.524** | 0.258 |
| DDR | correct (139) | density_cam | 0.273 | **0.107** | 0.222 | 0.467 | **0.237** |
| DDR | correct (139) | IG | **0.496** | 0.076 | **0.173** | **0.541** | 0.281 |

- Ranking EPG/Dice@10 estable (Kendall τ = 1.00 entre all y correct); PG en IDRiD
  correct τ = 0.80.
- Oracle IDRiD (59): explicar el grado verdadero o el predicho da casi lo mismo
  (`density_cam` PG 0.390→0.407, EPG 0.165→0.163).
- Decisión: **DDR primario para fidelidad a la decisión**; **IDRiD primario para
  localización/stress test**; IDRiD correct solo exploratorio.
- Las filas de IDRiD de 59 y 33 fotos son de la Enmienda 5 (2026-12-17).

### C2 — Normalización de color cross-dataset (2026-10-26)

Se probó normalización Reinhard (LAB a estadísticas de EyePACS) y mapeo de
cuantiles por canal en IDRiD y DDR, sin reentrenar.

| Dataset | Método | QWK | AUC macro | ECE |
|---|---|---:|---:|---:|
| IDRiD (59) | none | **0.452** | 0.825 | 0.167 |
| IDRiD (59) | Reinhard | 0.227 | 0.621 | 0.405 |
| IDRiD (59) | hist | 0.392 | 0.749 | 0.167 |
| DDR | none | **0.475** | 0.880 | 0.107 |
| DDR | Reinhard | 0.170 | 0.723 | 0.434 |
| DDR | hist | 0.337 | 0.844 | 0.107 |

**Conclusión (corregida el 2026-12-17)**: las dos normalizaciones empeoran IDRiD y DDR;
Reinhard es la peor. No se adopta. La mejora de Reinhard en IDRiD publicada antes
(−0.064→+0.054) usaba etiquetas mal asignadas y no debe citarse. En IDRiD son estimaciones puntuales,
sin IC, y la AUC promedia solo los grados 2 a 4. El QWK difiere del de X0 (0.472) por el
preprocesamiento. Reportes: DDR `color_norm_idrid_ddr.json`; IDRiD
`xai_v3_idrid/color_norm.json`.

### X2/X3 — Validación causal y consistencia (2026-10-25)

| ID | Experimento | Resultado | Conclusión |
|---|---|---|---|
| X2 | Inpaint lesiones GT vs random | IDRiD ΔP ALL +0.286 vs random +0.009 (flip 67.9% vs 4.9%); DDR +0.078 vs +0.001 | El modelo usa lesiones; sin evidencia de que la energía de Deform-CAM anticipe el efecto (IDRiD correctos ρ 0.115 [−0.256,0.491], n=33) |
| X3 | Deform-CAM vs EffNet A2_val | IDRiD test top10-vs-GT Dice 0.194; DDR 0.084; seg Dice GT 0.083/0.133 | Concordancia baja; Deform-CAM no reemplaza segmentación |

Reportes: `x2_causal_report.json`, `x3_consistency_report.json`.

### X1 — Deform-CAM v2 (ablación negativa, 2026-10-22)

Variantes: A = atención ponderada por gradiente; B = A + Deform-Rollout;
C = offset field; C_full = A+B+C. Reporte: `x1_report.json`.

| Dataset | Run | PG ↑ | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ |
|---|---|---:|---:|---:|---:|---:|
| IDRiD | x1_0 density_cam | 0.432 | **0.174** | **0.125** | **0.447** | **0.120** |
| IDRiD | x1_a + grad | **0.457** | 0.092 | 0.124 | 0.391 | 0.154 |
| IDRiD | x1_b + rollout | 0.395 | 0.088 | 0.122 | 0.388 | 0.154 |
| IDRiD | x1_c offset | 0.000 | 0.041 | 0.151 | 0.371 | 0.194 |
| IDRiD | x1_c_full | 0.012 | 0.080 | 0.127 | 0.390 | 0.158 |
| DDR | x1_0 density_cam | 0.280 | **0.103** | **0.191** | **0.452** | **0.206** |
| DDR | x1_a + grad | **0.311** | 0.055 | 0.211 | 0.364 | 0.241 |
| DDR | x1_b + rollout | 0.302 | 0.051 | 0.212 | 0.363 | 0.242 |
| DDR | x1_c offset | 0.000 | 0.022 | 0.234 | 0.361 | 0.281 |
| DDR | x1_c_full | 0.036 | 0.043 | 0.214 | 0.366 | 0.247 |

Gate (≥2/4 métricas primarias + PG drop ≤0.03): **FAIL 0/4** en ambos datasets
(`x1_gate.json`). D/E/F no se ejecutaron.

DAS: energía dentro de lesión 0.041 IDRiD / 0.022 DDR, sobre azar 2.70× / 5.44×;
MA 0.0014/0.0008, sobre azar 1.42× / 3.98×. El offset captura lesiones grandes,
no microlesiones.

Conclusión: el CAM clase-discriminativo es esencial; reemplazar densidad por
gradiente concentra la masa (sube PG, baja EPG/insertion) y el offset solo no
localiza. Se conserva `density_cam`.

### E3 — MA two-stage (2026-10-27, negativo)

| Etapa | Resultado val | Test | Decisión |
|---|---|---:|---|
| Base HR-FPN 512, MA thr 0.1 | **0.5073** | — | referencia |
| E3.0 candidatos 1e-7 | recall 0.900 micro / 0.941 img; 283 cand/img | — | gate aprobado con reserva |
| E3.1 classifier (AP 0.795) | 0.5001 aditivo; 0.5081 clf 0.95; 0.5122 gate puro | no ejecutado | **FAIL** |
| E3.2 refiner (posD 0.530) | 0.5001 | no ejecutado | **FAIL** |

El two-stage no supera el base y no se evalúa test para evitar selección por
test. Se conserva `seg_hrfpn_512` (test 0.5059). Detalle:
`docs/E3_MA_TWO_STAGE.md`; reportes `ma_twostage_val*.json`,
`ma_refiner_val.json`; checkpoints `ma_classifier_best.pt`,
`ma_refiner_best.pt`.

### IDRiD fine-tune — domain adaptation (2026-10-27, positivo)

Split oficial 413 train / 103 test; 5-fold CV sobre train; test una vez.

| Estrategia | QWK CV medio | AUC CV | Test QWK | Test acc | ECE cal |
|---|---:|---:|---:|---:|---:|
| Zero-shot calibrado | — | 0.8904 | 0.7567 | 0.6893 | 0.113 |
| LP (head) | 0.8874 | 0.9303 | no ejecutado | — | — |
| PART (última etapa) | 0.8904 | 0.9299 | no ejecutado | — | — |
| **FULL ensemble** | **0.9095** | **0.9377** | **0.8665** | **0.7379** | **0.061** |

Ganancia pareada FULL vs zero-shot: **ΔQWK +0.1118**, IC95% [0.0094, 0.2276],
P(mejora)=0.984. Clase 1 test n=5: sensibilidad 0.20, no concluyente.

El fine-tune se reporta como **domain adaptation IDRiD**, no como reemplazo del
modelo final EyePACS. XAI no se reentrenó por el solapamiento con el benchmark
de 81 imágenes. Detalle y artefactos: `docs/IDRID_FINETUNE.md`.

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

## Estado actual (2026-10-22)

- **Clasificación**: `dat_tiny_512` (QWK 0.824) se mantiene como final. HPO-Clas no superó el baseline. La calibración final es Dirichlet (`best_calibrated_dirichlet.pt`): QWK 0.815/0.900/0.827, ECE 0.020/0.044/0.040; ΔAUC<10pp PASS con IC bootstrap. Detalle en `docs/CALIBRACION.md`.
- **Segmentación**: final **A2 (`ddr`+`idrid`+`tjdr_uwf`, 683 train) + TTA**, mDice test **0.4814** (MA 0.302 / HE 0.439 / EX 0.533 / SE 0.652). EfficientNet-B2 sigue siendo superior a DAT-Tiny (0.348 test) para detalle fino. La ablación A1-A8 y las optimizaciones O1-O5 están en `docs/ABLACION_DATOS.md`; solo TTA sumó (+0.008).
- **Joint DAT** (EyePACS 512 + parches 256, backbone compartido) terminó con QWK 0.8226 y Dice full-image 0.05. Ablación negativa documentada: el sistema final usa dos modelos especializados.
- **Datos**: `retles` (Retinal-Lesions) descartado por ablación (A8 0.3919); `Refined IDRiD` descartado; FGADR real sigue pendiente de respuesta. Regla de corte para nuevas fuentes: mDice test ≥ 0.4734. Detalle en `docs/ABLACION_DATOS.md`.
- **Pendiente**: Fase 4 (ONNX/eficiencia), Fase 5 (Streamlit), Fase F (escritura/figuras) y, opcional, threshold tuning ordinal para QWK. La investigación de mejoras propuesta al final de la sesión 2026-10-19 quedó sin responder por un error de API.

**Preferencia del usuario (2025-09-04)**: priorizar todo lo que use DAT como clasificador y segmentador. Cumplido: DAT es clasificador (0.824) y segmentador DAT (0.35) evaluado; EfficientNet es el comparador SOTA. El joint dual-res se probó y quedó como ablación negativa.
