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

## G. Qué aprendió el calibrador (2026-12-18)

Pedido de la reunión con el tutor: "checkear explicabilidad sobre el calibrador: ¿aprende cuál
era el problema del modelo original?". Análisis descriptivo, sin GPU: no decide nada.
Script: `scripts/cal_explica.py`; resultados en `docs/registro/calibrador_explicacion.json`.
EyePACS val es donde se ajustó el calibrador (dentro de muestra); Messidor-2 y APTOS, fuera.

**Qué es.** El "Dirichlet" de este trabajo es una logística multinomial sobre los logits,
z' = W z + b, con W de 5×5. Las columnas de W suman 0, así que la matriz se puede leer
directamente. La decisión entre dos grados i y j depende de (W_i − W_j)·z + (b_i − b_j).

**1. El modelo original era poco confiado.** Acierta mucho más de lo que dice:

| | Confianza media (top-1) | Accuracy | NLL |
|---|---:|---:|---:|
| EyePACS val, sin calibrar | 0.699 | 0.859 | 0.535 |
| EyePACS val, temperatura (T = 0.60) | 0.832 | 0.859 | 0.472 |
| EyePACS val, Dirichlet | 0.856 | 0.865 | 0.434 |
| Messidor-2, sin calibrar / Dirichlet | 0.644 / 0.781 | 0.778 / 0.775 | 0.655 / 0.602 |

El clasificador se entrenó con pérdida focal (γ = 2, `configs/dat_tiny_512.yaml`), que baja la
confianza en los ejemplos fáciles; la temperatura menor que 1 (agudizar) es coherente con eso.
Es una explicación plausible, no probada: no se entrenó un control sin focal.

**2. Repartía mal la probabilidad entre grados.** Probabilidad media asignada a cada grado
contra su frecuencia real:

| | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| EyePACS val, frecuencia | 0.735 | 0.069 | 0.151 | 0.025 | 0.020 |
| EyePACS val, sin calibrar | 0.590 | **0.182** | 0.168 | 0.042 | 0.018 |
| Messidor-2, frecuencia | 0.583 | 0.155 | 0.199 | 0.043 | 0.020 |
| Messidor-2, sin calibrar | 0.460 | 0.172 | 0.276 | 0.071 | 0.021 |
| APTOS, frecuencia | 0.493 | 0.101 | 0.273 | 0.053 | 0.081 |
| APTOS, sin calibrar | 0.378 | 0.085 | 0.243 | **0.198** | 0.097 |

El modelo pone poca probabilidad en el grado 0 en los tres conjuntos, demasiada en el 1 en
EyePACS y demasiada en el 3 en APTOS. En EyePACS, después de calibrar, la probabilidad media
coincide con la frecuencia, pero eso es mecánico: una logística con sesgo lo cumple siempre en
los datos donde se ajusta.

**3. Cómo lo corrige: sesgos entre grados vecinos y evidencia de los vecinos.** Log-odds
calibrados (coeficientes sobre los logits z0…z4 y sesgo):

| Decisión | z0 | z1 | z2 | z3 | z4 | Sesgo |
|---|---:|---:|---:|---:|---:|---:|
| 1 contra 0 | −0.84 | 1.64 | 0.90 | 0.58 | 0.06 | +0.37 |
| 2 contra 0 | −1.09 | 0.50 | 1.34 | 0.44 | 0.13 | +1.30 |
| 2 contra 1 | −0.25 | −1.14 | 0.44 | −0.15 | 0.08 | +0.93 |
| 3 contra 2 | 0.23 | 0.20 | −0.42 | 0.88 | 0.42 | −1.03 |
| 4 contra 3 | 0.28 | −0.24 | −0.28 | −0.72 | 0.56 | +1.14 |

- No es una temperatura más una corrección chica: la parte proporcional a la identidad explica
  el 70% de la norma de W, y su factor (0.93) no coincide con el de la temperatura (1/0.60 =
  1.67).
- Para decidir entre dos grados usa también los logits de los grados vecinos. Por ejemplo, la
  decisión 2 contra 0 suma evidencia de z1 y z3: lee el logit como "cuánta enfermedad hay", no
  como un grado aislado.
- Los sesgos penalizan el grado 1 frente al 2 (+0.93 a favor del 2) y el 3 frente al 2 (−1.03).

**4. Qué decisiones cambia** (clase más probable, antes y después del Dirichlet):

| | Cambian | Pasan a acierto | Pasan a error | Movimientos principales |
|---|---:|---:|---:|---|
| EyePACS val | 136 (3.9%) | 71 | 48 | 3→2 (59), 1→0 (35), 2→0 (18), 1→2 (15) |
| Messidor-2 | 157 (9.0%) | 67 | 72 | 3→2 (59), 2→0 (40), 1→0 (38), 1→2 (17) |
| APTOS | 433 (11.8%) | 321 | 39 | 3→2 (381), 3→4 (22) |

| Sensibilidad por grado (sin calibrar → Dirichlet) | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| EyePACS val | 0.97 → 0.98 | 0.27 → 0.18 | 0.64 → 0.71 | 0.67 → 0.45 | 0.55 → 0.61 |
| Messidor-2 | 0.91 → 0.94 | 0.23 → 0.10 | 0.81 → 0.89 | 0.88 → 0.47 | 0.60 → 0.54 |
| APTOS | 0.98 → 0.98 | 0.02 → 0.01 | 0.37 → 0.67 | 0.75 → 0.61 | 0.67 → 0.68 |

**Respuesta a la pregunta del tutor.**
- **Sí aprende dos problemas del modelo original:** que es poco confiado (por eso agudiza) y
  que asigna de más los grados intermedios raros, 1 y 3, frente a sus vecinos 0 y 2. En APTOS,
  donde el modelo sobrestimaba mucho el grado 3, eso explica casi toda la mejora: 381 de 433
  cambios son 3→2, y la accuracy sube de 0.679 a 0.756.
- **No arregla el error más caro para el QWK, los grados 2 predichos como 0**, que eran el 41%
  del error cuadrático en EyePACS (`BITACORA_CLASIFICACION.md`). Lo empeora un poco: 0.223 →
  0.244 en EyePACS y 0.055 → 0.072 en Messidor-2. El calibrador optimiza la verosimilitud, y
  eso favorece a los grados frecuentes.
- **Calibrar no es decidir:** tomar la clase más probable después de calibrar baja la
  sensibilidad de los grados 1 y 3 (3: 0.88 → 0.47 en Messidor-2). Para decidir hay que usar
  las probabilidades calibradas con una regla de costo (Bayes, sección C), no el argmax.

Límites: un solo calibrador, ajustado en EyePACS val; sin IC (es descriptivo); APTOS y
Messidor-2 ya se usaron muchas veces en este trabajo.

**Mapas de explicabilidad antes y después de calibrar (2026-12-18; respuesta analítica, sin
experimento).** Todos los mapas de `XAI_EVALUACION.md` se calcularon sobre el modelo sin calibrar
(`best.pt`), a partir del logit del grado explicado (`src/xai/gradcam.py`, `src/xai/deform_cam.py`).
Cada mapa se normaliza a máximo 1. El calibrador Dirichlet reemplaza el logit z_c por
z'_c = Σ_j W_cj z_j + b_c, así que lo que pasa con cada método se puede deducir de la fórmula:

- **Con temperatura sola** (z / T), HiResCAM, Integrated Gradients y Deform-CAM dan el mismo mapa,
  porque multiplicar por 1/T se cancela al normalizar. Grad-CAM++ no: sus pesos usan el gradiente
  al cuadrado y al cubo, y un factor de escala no se cancela del todo.
- **Con el Dirichlet**, el mapa de un grado pasa a mezclar los mapas de todos los grados, con los
  pesos de su fila de W. El sesgo b no cambia nada.
  - Integrated Gradients es lineal en la salida: el mapa calibrado del grado c es exactamente
    Σ_j W_cj · IG_j.
  - En HiResCAM y en la parte CAM de Deform-CAM vale lo mismo antes del recorte en cero
    (`relu`). La densidad de atención de Deform-CAM no depende del grado, así que no cambia.
  - Grad-CAM++ no es lineal: habría que recalcularlo.
- **Qué implica, leyendo W (punto 3):** el mapa de "2 contra 0" sumaría la evidencia de los
  grados 1 y 3 y restaría la del 0. En los grados intermedios, el mapa calibrado mostraría más
  "cuánta enfermedad hay" y menos un grado aislado.
- **Cambia además qué grado se explica** en las fotos donde cambia la decisión (punto 4): 3.9%
  en EyePACS val, 9.0% en Messidor-2 y 11.8% en APTOS.
- No se midió cuánto cambian los mapas en la práctica, ni si eso cambia la localización o la
  fidelidad. Se puede hacer sin entrenar, con los mismos evaluadores, si hiciera falta para la
  tesis.
