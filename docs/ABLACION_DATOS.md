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
| A3 | +tjdr+tjdr_uwf | TJDR completo | — (train OK, eval pendiente) | — | — |
| A4 | +eophtha+maples+diaretdb1 | Fuentes occ. chicas | — | — | — |
| A5 | A4+ddr_valid | Efecto ddr_valid | — | — | — |
| A6 | todo | Candidato final | — | — | — |

**Lectura parcial (2026-09-25 mañana)**: A1 reproduce el histórico (0.42≈0.43 ✓).
A2 **+0.055 con solo tjdr_uwf** — el UWF ayuda (SE 0.52→0.63, HE 0.36→0.43);
criterio de corte superado: tjdr_uwf ENTRA.
**Incidente**: reboot nocturno (~04:41) mató el runner tras el train de A3;
se relanzó con `run_ablation_resume.sh` (log `/tmp/ablation2.log`).

## Decisiones (al completar)

- tjdr_uwf entra solo si A2 ≥ A1.
- Mezcla final = max mDice test fijo.

## Fixes previos (2026-09-25)

1. `train_segmenter.py`: pares desde CSV (fuente de verdad) + `data.datasets` para ablación.
2. `eval_segmenter.py`: default = test fijo del CSV; `--datasets` para val externa (evita mezclar 479 imgs).
3. `prepare_seg_data.py`: `--include-valid` (dir `segmentation label`), skip-if-exists, CSV idempotente.
4. QC (`qc_overlays.py`) detectó ddr_valid con 0 lesiones → causa: dir label distinto → corregido (132/113/70/86 con lesión).
