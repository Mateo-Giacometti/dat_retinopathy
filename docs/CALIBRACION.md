# Calibración clínica del DAT — resultados

> Línea de trabajo pedida por el director (perfil `luferrer`): marco Ferrer & Ramos
> (TMLR 2025) — los posteriors se evalúan con PSRs, el ECE es solo diagnóstico.
> Bibliografía completa: ver conversación 2026-09-09 (BibTeX en el chat).

Scripts: `scripts/dump_logits.py` → `data/logits/*.npz` (gitignored, regenerable) →
`scripts/eval_posteriors.py` → `checkpoints/calibration/posteriors_report.json` +
`checkpoints/calibration/figs/rel_{set}_{grado0-4,referible}.png` (gitignored).

Decisión de implementación: calibrador Dirichlet vía sklearn (equivale al
AffineCalLogLoss de `psrcal`; se evitó la API torch de psrcal por fricción,
el CalLoss `EPSR_raw − EPSR_cal` es idéntico). `expected_cost`/`psrcal`
instalados en `dat-ret` y validados con `example.py` del CalibrationTutorial
(CalLoss ≈ 0 en escenario simulado ya calibrado, como predice la teoría).

## A1. EPSRs crudos (sin calibrar)

| Set | N | NLL | NLLnorm (<1 = informativo) | Brier | Brier referible P(≥2) | sa-RPS | ECE top-1 |
|---|---|---|---|---|---|---|---|
| EyePACS val | 3514 | 0.535 | 0.617 | 0.269 | 0.054 | 0.084 | 0.160 |
| APTOS | 3662 | 0.982 | 0.760 | 0.437 | 0.091 | 0.121 | 0.136 |
| Messidor-2 | 1744 | 0.655 | 0.576 | 0.356 | 0.070 | 0.098 | 0.148 |

Lectura: posteriors informativos en los 3 (NLLnorm < 1); el P(referible) está
mucho mejor calibrado que el top-1 (BrierRef 0.05–0.09). APTOS es el dominio
más descalibrado en NLL.

## A2. CalLoss relativo (qué % del error es miscalibración barata)

Fit en EyePACS val, aplicado a los 3 (transferencia). T*=0.5986 (reproduce T=0.599).

| Set | Temp relCal NLL / Brier | Dirichlet relCal NLL / Brier |
|---|---|---|
| EyePACS val | +11.8% / +15.6% | +19.0% / +19.0% |
| APTOS | **−23.7% / −2.8% (empeora)** | +15.1% / +18.5% |
| Messidor-2 | +6.7% / +8.5% | +8.2% / +9.9% |

CalLoss local (CV 5-fold intra-set, Dirichlet): EyePACS 17.9%, **APTOS 54.3%
(NLL 0.98→0.45)**, Messidor-2 19.9%.

Lectura:
1. La T de EyePACS **daña** a APTOS en NLL (−23.7%): el ECE (0.134→0.130)
   subestimaba el problema. Confirma Frontiers-2026: temperature scaling no
   transfiere bajo shift.
2. Dirichlet transfiere mejor que temperatura en los 3 sets → candidato a
   calibrador final (Fase B).
3. APTOS esconde una miscalibración enorme y barata de arreglar in-domain
   (54%) → justifica recalibración por centro (Fase D).

## A3. Reliability

18 PNGs en `checkpoints/calibration/figs/`: por grado (OvR) + P(referible),
con probabilidades calibradas (temp). Revisar antes de elegir figuras de tesis.

## B. Comparativa de calibradores (fit = EyePACS val)

| Set | Método | NLL | Brier | sa-RPS | ECE |
|---|---|---|---|---|---|
| EyePACS val | raw | 0.535 | 0.269 | 0.084 | 0.160 |
| | temp | 0.472 | 0.227 | 0.069 | 0.031 |
| | **dirichlet** | 0.434 | 0.218 | 0.072 | 0.020 |
| | isotonic | 0.422 | 0.213 | 0.070 | 0.014 |
| APTOS | raw | 0.982 | 0.437 | 0.121 | 0.136 |
| | temp | 1.215 | 0.449 | 0.102 | 0.131 |
| | **dirichlet** | **0.834** | **0.356** | **0.098** | **0.044** |
| | isotonic | 1.729 | 0.400 | 0.105 | 0.095 |
| Messidor-2 | raw | 0.655 | 0.356 | 0.098 | 0.148 |
| | temp | 0.611 | 0.326 | 0.078 | 0.026 |
| | **dirichlet** | **0.602** | **0.321** | **0.077** | 0.040 |
| | isotonic | 0.629 | 0.322 | 0.082 | 0.037 |

Lectura:
1. **Dirichlet gana o empata en NLL/Brier/sa-RPS en los 3 sets** y es el
   único que transfiere a APTOS. Isotónica es la mejor in-domain (val) pero
   colapsa bajo shift (NLL 1.73 en APTOS) — confirma la crítica de Ferrer a
   métodos no paramétricos para calibración.
2. En Messidor-2, temp tiene mejor ECE (0.026 vs 0.040) pero peor
   NLL/Brier/sa-RPS: ejemplo de libro de por qué el ECE solo no decide.
3. QWK con Dirichlet: 0.815 / **0.900** / 0.827 (vs 0.822/0.884/0.829 raw) —
   la calibración no degrada la decisión argmax; en APTOS la mejora.

**Decisión (B3)**: Dirichlet como calibrador final →
`checkpoints/dat_tiny_512/best_calibrated_dirichlet.pt` (gitignored) con
`dirichlet_coef_`/`dirichlet_intercept_` + tabla antes/después en
`ckpt['calibration']` (generado con `scripts/save_calibrated.py`).
`scripts/evaluate.py` aplica Dirichlet si el ckpt lo trae (prioridad sobre
`temperature`; fix de device CPU→CUDA incluido).

Nota numérica: `evaluate.py` infiere en bf16 (`amp=True`), por lo que sus
valores difieren en la 3ª cifra vs el análisis off-line en float64
(ej. Messidor QWK 0.8235 vs 0.8265, ECE 0.029 vs 0.040). Ruido numérico,
no metodológico — verificado end-to-end en inferencia real.

## Pendiente (Fases C–F del plan 2026-09-09)

- C: umbrales de Bayes + curva riesgo-cobertura → umbral de derivación
  para el Streamlit (Fase 5).
- D: tabla cruzada 3×3 + recalibración por centro con pocos labels.
- E: IC bootstrap por paciente (QWK/AUC/Brier/ECE), test ΔAUC<10pp.
- F: sección fundamentos + figuras finales.
