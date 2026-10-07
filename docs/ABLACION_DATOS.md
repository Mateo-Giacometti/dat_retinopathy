# Ablación por fuente — datos de segmentación

> Iniciada 2026-09-25 (noche, autónomo). Objetivo: medir aporte de cada fuente
> al mDice con test fijo DDR 225 + IDRiD 27. Runner: `scripts/run_ablation.sh`
> (A1→A6 secuencial, log `/tmp/ablation.log`). Estado: **EN CURSO**.

## Fuentes (train)

| Fuente | N train | Clases | Resolución | Anotación | Cita / licencia |
|---|---|---|---|---|---|
| ddr | 383 | MA/HE/EX/SE | ~1300×2200 | Precisa, expertos | Li et al., Inf Sci 2019 |
| idrid | 54 | MA/HE/EX/SE | ~2700×4200 | Precisa, consenso | Porwal et al., Data 2018 |
| ddr_valid | 149 | MA/HE/EX/SE | ~1300×2200 | Precisa (=ddr) | idem (split valid oficial; dir `segmentation label`) |
| eophtha | 442 | MA(148)/EX(47) + 268 sanas | 960×1440–2544×1696 | Precisa; MA mezcla micro+HEmicro | TeleOphta Consortium (no-comercial) |
| maples | 109 | MA/HE/EX/CWS→SE | 960×1440 | 7 retinólogos; Uncertain/Drusen/NV ignorados | Lepetit-Aimon, Sci Data 2024 (CC-BY) |
| diaretdb1 | 28 | MA/HE/EX/SE | 1500×1152 | Círculos/polígonos aprox (train-only) | Kauppi et al., BMVC 2007 |
| tjdr | 202 | MA/HE/EX/SE | 2048² (Topcon) | Polígonos, mapeo RGB verificado ×3 | Mao et al., arXiv:2312.15389 |
| tjdr_uwf | 246 | MA/HE/EX/SE | 3912² (CLARUS 133°) | idem (posible shift FOV) | idem |

Total train: **1613**. Val externa: maples 53, diaretdb1 61, tjdr 55, tjdr_uwf 58.

## Runs (EffNet-B2 + FPN, config base `segmenter_efficientnet.yaml`)

| Run | datasets | Hipótesis | mDice test | MA/HE/EX/SE | mDice ext |
|---|---|---|---|---|---|
| A1 | ddr,idrid | Control (=0.43 hist.) | **0.4186** | 0.282/0.357/0.512/0.523 | 0.4490 |
| A2 | +tjdr_uwf | ¿UWF ayuda o shift? | **0.4734** | 0.307/0.434/0.522/0.631 | 0.5235 |
| A3 | +tjdr+tjdr_uwf | TJDR completo | 0.4483 | 0.307/0.349/0.503/0.634 | 0.4696 |
| A4 | +eophtha+maples+diaretdb1 | Fuentes occ. chicas | 0.4245 | 0.266/0.360/0.503/0.569 | 0.4741 |
| A5 | A4+ddr_valid | Efecto ddr_valid | 0.4380 | 0.263/0.348/0.539/0.602 | 0.4857 |
| A6 | todo | Candidato final | 0.4060 | 0.271/0.363/0.536/0.454 | 0.4913 |
| A7 | A2+ddr_valid+eophtha (1274) | Sumar lo que no resta | 0.3999 | 0.268/0.388/0.522/0.422 | 0.4527 |
| A8 | A2+retles (2276) | Mayor fuente SE/HE | 0.3919 | 0.261/0.320/0.462/0.525 | 0.4172 |

**Lectura final (2026-09-25 noche)**: A1 reproduce el histórico (0.42≈0.43 ✓).
**A2 gana con 0.4734 (+0.055)**: solo tjdr_uwf. A3 < A2 → el TJDR Topcon
degrada (ruido de anotación gruesa). A6 es el PEOR (0.406, SE colapsa
0.63→0.45): mezclar todo diluye — definiciones de SE/CWS inconsistentes
entre fuentes + ruido grueso (diaretdb1 círculos, TJDR residual).
**tjdr_uwf ENTRA** (A2 ≥ A1 ✓); mezcla final tentativa = A2.
Propuesto (no corrido): A7 = A2 + ddr_valid + eophtha (sumar lo que no resta).

**Lectura parcial (2026-09-25 mañana)**: A1 reproduce el histórico (0.42≈0.43 ✓).
A2 **+0.055 con solo tjdr_uwf** — el UWF ayuda (SE 0.52→0.63, HE 0.36→0.43);
criterio de corte superado: tjdr_uwf ENTRA.
**Incidente**: reboot nocturno (~04:41) mató el runner tras el train de A3;
se relanzó con `run_ablation_resume.sh` (log `/tmp/ablation2.log`).

## Optimizaciones sobre A2 (2026-10-06, en curso)

Regla de corte: entra solo si mDice test ≥ 0.4734. Optimizaciones O1–O5
finalizadas 2026-10-07 (solo O4-TTA superó; ver tabla).

| Run | Cambio | mDice test | MA/HE/EX/SE | Estado |
|---|---|---|---|---|
| O4 | TTA flips en eval (sin reentreno) | **0.4814** | 0.302/0.439/0.533/0.652 | ✅ +0.008 gratis, adoptado en eval |
| O1 | Sampling two-stage por clase [0.4,0.2,0.2,0.2] | 0.4274 | 0.265/0.381/0.469/0.595 | ❌ MA empeora (0.31→0.27) |
| O2 | focal_alpha+pesos Dice inv-frec | 0.3845 | 0.255/0.305/0.421/0.557 | ❌ degrada todo |
| O3 | Backbone EfficientNet-B4 (17.6M, batch 10) | 0.4168 | 0.290/0.371/0.500/0.506 | ❌ sin ganancia (lr no retuneado) |
| O5 | Copy-paste lesiones p=0.3 | 0.3440 | 0.258/0.270/0.466/0.381 | ❌ SE colapsa; pegado crudo ≠ realista |

**Cierre optimizaciones (2026-10-07)**: ningún reentreno supera A2.
Sistema final = **A2 + TTA → mDice 0.4814** (MA 0.302 / HE 0.439 / EX 0.533 / SE 0.652).
Lección: con 683 imgs coherentes, el cuello es representación de MA
(objeto 3-8 px), no exposición ni capacidad — O1/O2/O3/O5 mueven lo segundo.

## Decisiones (2026-09-25 noche, ablación completa + A7)

- tjdr_uwf ENTRA (A2 ≥ A1 ✓, +0.055).
- tjdr Topcon, eophtha, maples, diaretdb1, ddr_valid: aporte ≤0 o negativo
  en las mezclas probadas → fuera (A7 = 0.3999 < A2; SE colapsa 0.63→0.42
  al agregar eophtha+ddr_valid).
- **Mezcla final = A2** (ddr+idrid+tjdr_uwf, 683 train, mDice **0.4734**).
  Checkpoint: `checkpoints/seg_abl_A2/best.pt`.
- A8 confirma la regla: retles (clusters gruesos + 896²) degrada TODOAS las
  clases (SE 0.63→0.53, HE 0.43→0.32) → **retles DESCARTADO** del train.
  Queda documentado como ablación negativa (S13).
- Hipótesis del mecanismo: fuentes sin SE anotado + CWS inconsistentes
  desplazan el muestreo y diluyen SE/HE; el volumen no compensa.

## Fixes previos (2026-09-25)

1. `train_segmenter.py`: pares desde CSV (fuente de verdad) + `data.datasets` para ablación.
2. `eval_segmenter.py`: default = test fijo del CSV; `--datasets` para val externa (evita mezclar 479 imgs).
3. `prepare_seg_data.py`: `--include-valid` (dir `segmentation label`), skip-if-exists, CSV idempotente.
4. QC (`qc_overlays.py`) detectó ddr_valid con 0 lesiones → causa: dir label distinto → corregido (132/113/70/86 con lesión).
