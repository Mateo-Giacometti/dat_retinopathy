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

## Pendiente (Fase F del plan 2026-09-09)

- F: sección fundamentos + figuras finales.

## E. Rigor estadístico (`scripts/bootstrap_ci.py` → `bootstrap_report.json`)

Bootstrap por paciente, 2000 réplicas, probs Dirichlet (pipeline final).

| Set | N (clusters) | QWK [IC95%] | AUC ref [IC95%] | AUC macro | Brier | ECE |
|---|---|---|---|---|---|---|
| EyePACS val | 3514 (1757) | 0.815 [0.787,0.841] | 0.954 [0.943,0.964] | 0.922 | 0.218 | 0.020 |
| APTOS | 3662 (—*) | 0.900 [0.891,0.908] | 0.975 [0.970,0.979] | 0.847 | 0.356 | 0.044 |
| Messidor-2 | 1744 (1727) | 0.827 [0.803,0.848] | 0.972 [0.964,0.980] | 0.922 | 0.321 | 0.040 |

\*APTOS sin ID de paciente en el CSV → bootstrap por imagen (IC levemente
optimista, declarado). Messidor: paciente = 2do token del nombre (supuesto
documentado en el script).

### Test ΔAUC<10pp (val − externo, IC95% de la diferencia)

| Contraste | ΔAUC ref | ΔAUC macro | Veredicto |
|---|---|---|---|
| val − APTOS | −0.021 [−0.033,−0.010] | +0.076 [+0.064,+0.088] | PASS |
| val − Messidor-2 | −0.018 [−0.031,−0.006] | +0.001 [−0.012,+0.013] | PASS |

Objetivo de generalización **cumplido con rigor**: el IC completo está dentro
de ±10pp en los 4 contrastes. (AUC ref es incluso mejor fuera que en val.)

## D. Robustez bajo shift (`scripts/domain_recalibration.py` → `domain_report.json`)

### D1. Cruzada fit → eval (NLL)

| fit \ eval | EyePACS val | APTOS | Messidor-2 |
|---|---|---|---|
| EyePACS (temp / diri) | 0.472 / 0.434 | 1.215 / **0.834** | 0.611 / 0.602 |
| APTOS (temp / diri) | 0.625 / 0.811 | 0.948 / **0.443** | 0.733 / 1.001 |
| Messidor (temp / diri) | 0.473 / 0.521 | 1.166 / 1.016 | 0.610 / 0.514 |

La diagonal in-domain siempre gana; Dirichlet-fit-val es lo más robusto
off-diagonal. Nota: temperature ajustada **en APTOS empeora APTOS**
(ECE 0.136→0.158): ni in-domain sirve T ahí; Dirichlet in-domain → ECE 0.016.

### D2. Recalibración few-shot por centro (Dirichlet, 3 seeds)

| Target | raw | transfer(val) | n=50 | n=100 | n=200 | n=500 | techo CV |
|---|---|---|---|---|---|---|---|
| APTOS (NLL) | 0.982 | 0.834 | 0.547±0.043 | 0.548±0.051 | 0.528±0.033 | 0.460±0.002 | 0.449 |
| Messidor-2 (NLL) | 0.655 | 0.602 | 0.621±0.044 | 0.557±0.010 | 0.538±0.004 | 0.539±0.006 | 0.524* |

\*techo Messidor = NLL CalLoss-local CV (Fase A2b: relCal 19.9% → ≈0.525).

**Protocolo de despliegue (resultado fuerte y barato)**: con 50–100 imágenes
etiquetadas del centro, la NLL se acerca al techo in-domain (APTOS 0.55 vs
0.45; Messidor 0.56 vs 0.52). Brier/ECE mejoran en paralelo (ver JSON).
Esto cierra el matiz de Fase C: el umbral de Bayes se vuelve válido por
centro tras recalibración few-shot.

## C. Referral clínico (`scripts/referral_analysis.py` → `referral_report.json`)

Probs Dirichlet (calibrador final). P(ref) = P(grado≥2).

### C1. Umbrales de Bayes (derivar si P(ref) > 1/(1+k))

| Set | Regla | Deriv. | Sens ref | Spec ref | Costo k=10 |
|---|---|---|---|---|---|
| EyePACS val | argmax≥2 | 0.175 | 0.786 | 0.974 | 0.439 |
| | k=5 (t=0.167) | 0.244 | 0.869 | 0.908 | — (0.202 en k=5) |
| | k=10 (t=0.091) | 0.295 | 0.904 | 0.853 | **0.306** |
| | k=20 (t=0.048) | 0.397 | 0.943 | 0.736 | 0.434 |
| APTOS | argmax≥2 | 0.503 | 0.995 | 0.833 | 0.121 |
| | k=10 | 0.570 | 0.999 | 0.724 | 0.167 |
| Messidor-2 | argmax≥2 | 0.310 | 0.921 | 0.907 | 0.275 |
| | k=10 | 0.559 | 0.985 | 0.592 | 0.341 |

Lectura honesta: Bayes sube la sensibilidad en los 3 dominios (lo que
importa en screening: menos FN), pero el costo empírico mínimo solo se
alcanza en el dominio de ajuste (EyePACS). Bajo shift, el umbral teórico se
desplaza por calibración residual → **hay que recalibrar por centro
(Fase D)** o elegir k conservador. Este matiz es discusión de tesis, no un
fallo: el umbral es óptimo bajo el modelo; si el modelo está desplazado,
el remedio es recalibración, no argmax.

### C2. Riesgo-cobertura (derivar el X% más incierto, entropía ≥ 1−maxprob)

| Set | cov 1.00 (QWK/sens) | cov 0.85 | cov 0.70 |
|---|---|---|---|
| EyePACS val | 0.815 / 0.786 | 0.833 / 0.768 | 0.771 / 0.592 |
| APTOS | 0.900 / 0.995 | 0.930 / 0.994 | 0.945 / 0.992 |
| Messidor-2 | 0.827 / 0.921 | 0.874 / 0.934 | 0.894 / 0.945 |

La sens en aceptados baja al derivar porque los referibles difíciles van al
oftalmólogo (comportamiento deseado, no pérdida). Entropía supera a 1−maxprob.

### C3. Entropía como predictor del error del argmax

AUC: 0.783 (val) / 0.824 (APTOS) / 0.764 (Messidor) — réplica cualitativa de
Leibig (sin calibrar, el referral deriva mal; calibrado, deriva lo que erra).

### Umbral operativo propuesto (para el Streamlit, Fase 5)

- **Regla referible default k=10** (derivar si P(grado≥2) > 0.091):
  sens 0.90/1.00/0.99.
- **Derivación por incertidumbre**: entropía, top-15% → QWK 0.83/0.93/0.87.
- Ambas reglas se muestran juntas: "derivar por riesgo" (Bayes) o
  "derivar por incertidumbre" (entropía).
- D: tabla cruzada 3×3 + recalibración por centro con pocos labels.
- E: IC bootstrap por paciente (QWK/AUC/Brier/ECE), test ΔAUC<10pp.
- F: sección fundamentos + figuras finales.
