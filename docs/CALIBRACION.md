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

## Pendiente (Fases B–F del plan 2026-09-09)

- B: comparativa formal temp vs Dirichlet (+ isotónica) y elección de
  calibrador final; actualizar `best_calibrated.pt` si corresponde.
- C: umbrales de Bayes + curva riesgo-cobertura → umbral de derivación
  para el Streamlit (Fase 5).
- D: tabla cruzada 3×3 + recalibración por centro con pocos labels.
- E: IC bootstrap por paciente (QWK/AUC/Brier/ECE), test ΔAUC<10pp.
- F: sección fundamentos + figuras finales.
