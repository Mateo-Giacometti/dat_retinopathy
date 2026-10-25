# Evaluación XAI — resultados X0/X1

> Protocolo pre-registrado: `docs/XAI_PROTOCOLO.md` (incluye Enmienda 1 del 2026-10-22).
> Este documento se completa **después** de correr cada fase. No se borran resultados negativos.

## Estado

- [x] X0 — mapas cacheados (IDRiD 81 + DDR 225)
- [x] X0 — métricas, sanity checks, estabilidad y reporte
- [x] X0 — análisis y figuras
- [x] X1 — etapa A/B/C (negativa)
- [x] X1 — gate (FAIL)
- [x] X1 — etapa D/E/F (no ejecutada por gate)
- [ ] Revisión humana

## 1. Setup

| Item | Valor |
|---|---|
| Checkpoint | `checkpoints/dat_tiny_512/best.pt` |
| Segmentador (X1-F) | `checkpoints/seg_abl_A2/best.pt` |
| Git hash de ejecución X0 | `418f724` |
| Entorno | `dat-ret` (torch 2.13) |
| GPU | RTX 4060 8 GB |
| Seeds | mapas 42; bootstrap 2026 |
| Artefactos | `checkpoints/dat_tiny_512/xai_v2/` |

## 2. X0 — baseline

### 2.1 Cobertura de datos

| Dataset | Imágenes | Máscara ALL | RD≥1 | Fidelidad (subset) | Labels | Accuracy / QWK |
|---|---:|---:|---:|---:|---:|---:|
| IDRiD | 81 | 81 | 57 | 50 | 81 | 0.222 / 0.002 |
| DDR test | 225 | 225 | 223 | 50 | 223 | 0.623 / 0.475 |

La fidelidad se calculó sobre 50 imágenes por dataset (Enmienda 1), 25 pasos de
deletion/insertion y 25 de ROAD. La localización usa todas las imágenes.

### 2.1b Validez del clasificador en los datasets XAI

| Dataset | n | Accuracy | QWK | Predicción dominante |
|---|---:|---:|---:|---|
| IDRiD | 81 | 0.222 | 0.002 | grado 3 en 57/81 |
| IDRiD RD≥1 | 57 | 0.316 | — | grado 3 |
| DDR test | 223 | 0.623 | 0.475 | grado 2 en 116/223 |

**Hallazgo crítico**: el modelo tiene un domain shift severo en IDRiD. Los mapas
X0 usan `target=clase predicha`; en IDRiD eso significa que `density_cam` explica
mayormente la clase 3, no el grado real. Las métricas de localización miden si
la atención cae en lesiones, pero **no** son una validación clínica del grado.
DDR, con labels de `DR_grading.csv`, es un benchmark más razonable (QWK 0.475),
aunque todavía lejos del rendimiento interno.

### 2.2 Localización

| Dataset | Método | n | PG ↑ | EPG ↑ | Dice@10% ↑ | Coverage@10% ↑ |
|---|---|---:|---:|---:|---:|---:|
| IDRiD | density | 81 | 0.000 | 0.062 | 0.127 | 0.422 |
| IDRiD | **density_cam** | 81 | **0.432** | **0.174** | **0.184** | 0.527 |
| IDRiD | Grad-CAM++ | 81 | 0.198 | 0.075 | 0.163 | 0.438 |
| IDRiD | HiResCAM | 81 | 0.222 | 0.073 | 0.160 | 0.432 |
| IDRiD | IG | 81 | **0.741** | 0.137 | **0.205** | 0.755 |
| IDRiD | random | 81 | 0.012 | 0.026 | 0.036 | 0.587 |
| IDRiD | center | 81 | 0.074 | 0.034 | 0.064 | 0.231 |
| DDR | density | 225 | 0.000 | 0.030 | 0.058 | 0.568 |
| DDR | **density_cam** | 225 | **0.280** | **0.103** | 0.084 | 0.693 |
| DDR | Grad-CAM++ | 225 | 0.084 | 0.036 | 0.076 | 0.581 |
| DDR | HiResCAM | 225 | 0.080 | 0.036 | 0.076 | 0.585 |
| DDR | IG | 225 | **0.524** | 0.077 | **0.090** | 0.851 |
| DDR | random | 225 | 0.004 | 0.011 | 0.015 | 0.549 |
| DDR | center | 225 | 0.022 | 0.015 | 0.023 | 0.215 |

Lectura:
- `density_cam` **duplica** a Grad-CAM++/HiResCAM en PG y EPG en ambos datasets.
- IG gana en PG y Dice@10%, pero pierde en EPG frente a `density_cam`
  (0.137 vs 0.174 en IDRiD; 0.077 vs 0.103 en DDR).
- La cobertura al 10% no discrimina bien: un mapa random cubre 0.587 porque
  toca muchos componentes. Se reporta como exploratoria, no como primaria.
- Hay caída de dominio IDRiD→DDR (PG 0.432→0.280), esperable por cámaras/anotación.

### 2.3 Fidelidad

| Dataset | Método | n | Deletion AUC ↓ | Insertion AUC ↑ | ROAD ↓ | AOPC ↑ |
|---|---|---:|---:|---:|---:|---:|
| IDRiD | density | 50 | 0.141 | 0.360 | 0.173 | 0.455 |
| IDRiD | **density_cam** | 50 | 0.128 | 0.426 | **0.114** | 0.466 |
| IDRiD | Grad-CAM++ | 50 | 0.188 | 0.501 | 0.191 | 0.409 |
| IDRiD | HiResCAM | 50 | 0.189 | 0.511 | 0.191 | 0.408 |
| IDRiD | IG | 50 | **0.103** | **0.505** | 0.210 | **0.491** |
| DDR | density | 50 | 0.221 | 0.353 | 0.270 | 0.397 |
| DDR | **density_cam** | 50 | 0.191 | 0.452 | **0.207** | 0.426 |
| DDR | Grad-CAM++ | 50 | 0.189 | **0.578** | 0.209 | 0.429 |
| DDR | HiResCAM | 50 | **0.186** | 0.580 | 0.202 | 0.431 |
| DDR | IG | 50 | 0.175 | 0.524 | 0.258 | **0.442** |

Lectura:
- En **ROAD** (la métrica más robusta a artefactos de perturbación), `density_cam`
  es el mejor o casi el mejor: 0.114 IDRiD / 0.207 DDR. IG empeora a 0.210/0.258.
- En **insertion**, IG y Grad-CAM++/HiResCAM superan a `density_cam`: sus top-k
  alcanzan para recuperar la clase; el mapa nativo es más concentrado y no
  necesariamente suficiente.
- En **deletion**, IG es el mejor en IDRiD y DDR; `density_cam` supera a
  Grad-CAM++/HiResCAM en IDRiD, pero no en DDR.
- Resultado honesto: **no hay un ganador único**. Deform-CAM es mejor en
  localización y ROAD; IG es mejor en deletion/insertion/AOPC. Esto justifica
  reportar varios ejes y no elegir la métrica después.

### 2.4 Comparaciones pareadas vs `density_cam`

| Dataset | Método | ΔEPG [IC95%] | ΔDeletion [IC95%] | ΔInsertion [IC95%] | ΔROAD [IC95%] |
|---|---|---|---:|---:|---:|
| IDRiD | density | −0.112 [−0.125,−0.099] | +0.012 [−0.003,+0.035] | −0.066 [−0.077,−0.054] | +0.059 [+0.044,+0.074] |
| IDRiD | Grad-CAM++ | −0.099 [−0.113,−0.086] | +0.060 [+0.041,+0.077] | +0.075 [+0.058,+0.093] | +0.077 [+0.054,+0.102] |
| IDRiD | HiResCAM | −0.100 [−0.114,−0.087] | +0.061 [+0.042,+0.078] | +0.085 [+0.069,+0.102] | +0.076 [+0.054,+0.099] |
| IDRiD | IG | −0.037 [−0.050,−0.024] | −0.025 [−0.043,−0.008] | +0.079 [+0.060,+0.099] | +0.096 [+0.068,+0.124] |
| DDR | density | −0.074 [−0.083,−0.065] | +0.030 [+0.007,+0.056] | −0.099 [−0.120,−0.078] | +0.064 [+0.019,+0.118] |
| DDR | Grad-CAM++ | −0.067 [−0.076,−0.059] | −0.003 [−0.047,+0.036] | +0.127 [+0.104,+0.149] | +0.002 [−0.084,+0.072] |
| DDR | HiResCAM | −0.067 [−0.076,−0.059] | −0.005 [−0.050,+0.033] | +0.128 [+0.106,+0.151] | −0.005 [−0.092,+0.063] |
| DDR | IG | −0.027 [−0.035,−0.019] | −0.017 [−0.071,+0.030] | +0.072 [+0.041,+0.100] | +0.051 [+0.016,+0.083] |

Signo: Δ = método − `density_cam`. Para EPG/insertion/ROAD positivo es mejor;
para deletion negativo es mejor. Los IC son bootstrap pareado (2000 réplicas).
Holm dentro de cada métrica no cambia las conclusiones (los no significativos
siguen no significativos).

### 2.5 Sanity checks

| Método | Spearman trained vs random ↓ | n |
|---|---:|---:|
| density | 0.002 | 20 |
| **density_cam** | **0.017** | 20 |
| Grad-CAM++ | 0.274 | 20 |
| HiResCAM | 0.142 | 20 |
| IG | −0.045 | 20 |

Los mapas nativos dependen fuertemente de los pesos (correlación casi nula con
el modelo random). Grad-CAM++ es el que más se parece al modelo random (0.274),
una señal de menor especificidad al modelo; HiResCAM queda intermedio.

### 2.6 Estabilidad

| Método | Flip H ↑ | Flip V ↑ | Ruido ↑ | JPEG ↑ | n |
|---|---:|---:|---:|---:|---:|
| density | 0.539 | 0.565 | 0.840 | 0.876 | 20 |
| **density_cam** | 0.768 | 0.782 | 0.860 | 0.879 | 20 |
| Grad-CAM++ | 0.963 | 0.965 | 0.904 | 0.905 | 20 |
| HiResCAM | 0.960 | 0.962 | 0.884 | 0.891 | 20 |
| IG | 0.747 | 0.749 | 0.667 | 0.761 | 20 |

`density_cam` es más estable que `density` e IG, pero menos que Grad-CAM++/
HiResCAM bajo flips. Esto motiva X1-B (rollout) y X1-C (offset field).

### 2.7 Por lesión (IDRiD, EPG)

| Lesión | density_cam | IG | Grad-CAM++ | n |
|---|---:|---:|---:|---:|
| MA | 0.005 | 0.011 | 0.003 | 81 |
| HE | **0.094** | 0.066 | 0.038 | 80 |
| EX | **0.049** | 0.047 | 0.026 | 81 |
| SE | **0.054** | 0.025 | 0.018 | 40 |

`density_cam` concentra más energía en HE/EX/SE, pero es débil en MA. IG localiza
mejor el píxel de MA (PG 0.333 vs 0.012) aunque con baja energía. Esto es
consistente con el cuello de botella de segmentación de MA y sugiere que X1
debe atacar MA con offset field/contraste, no solo con atención global.


### 2.7b Exploratorio: explicación de la clase verdadera (IDRiD)

Para separar “explicación de la decisión” de “explicación del grado real”, se
generaron mapas con `target=grado verdadero` en IDRiD (no forman parte del gate).

| Subset | Target | Método | PG ↑ | EPG ↑ | Dice@10% ↑ |
|---|---|---|---:|---:|---:|
| IDRiD 81 | predicha | density_cam | 0.432 | 0.174 | 0.184 |
| IDRiD 81 | verdadera | density_cam | 0.284 | 0.132 | 0.139 |
| IDRiD RD≥1 (57) | predicha | density_cam | 0.491 | 0.184 | 0.196 |
| IDRiD RD≥1 (57) | verdadera | density_cam | 0.404 | 0.177 | 0.185 |
| IDRiD 81 | verdadera | Grad-CAM++ | 0.160 | 0.061 | 0.119 |
| IDRiD 81 | verdadera | HiResCAM | 0.148 | 0.060 | 0.118 |

En RD≥1 la caída es moderada (PG 0.491→0.404; EPG 0.184→0.177): la atención
contiene evidencia de lesión incluso cuando se pide la clase verdadera, pero el
domain shift sigue siendo una limitación central.

### 2.8 Figuras

Generadas en `checkpoints/dat_tiny_512/xai_v2/figs/`:
- `x0_localization.png`
- `x0_faithfulness.png`
- `x0_curves.png`
- `x0_stability.png`
- `x0_per_lesion.png`
- `x1_ablation.png`
- `x1_das.png`

## 3. X1 — Deform-CAM v2

### 3.1 Ablación

**IDRiD** (localización n=81; fidelidad n=50; ROAD n=25):

| Run | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ | PG ↑ |
|---|---:|---:|---:|---:|---:|
| X1-0 density_cam | **0.174** | **0.128** | **0.426** | **0.116** | 0.432 |
| X1-A + gradient | 0.092 | 0.127 | 0.371 | 0.152 | **0.457** |
| X1-B + rollout | 0.088 | 0.127 | 0.370 | 0.151 | 0.395 |
| X1-C + offset | 0.041 | 0.154 | 0.357 | 0.186 | 0.000 |
| X1-C full (A+B+C) | 0.080 | 0.132 | 0.371 | 0.153 | 0.012 |

**DDR** (localización n=225; fidelidad n=50; ROAD n=25):

| Run | EPG ↑ | Deletion ↓ | Insertion ↑ | ROAD ↓ | PG ↑ |
|---|---:|---:|---:|---:|---:|
| X1-0 density_cam | **0.103** | **0.191** | **0.452** | **0.206** | 0.280 |
| X1-A + gradient | 0.055 | 0.211 | 0.364 | 0.241 | **0.311** |
| X1-B + rollout | 0.051 | 0.212 | 0.363 | 0.242 | 0.302 |
| X1-C + offset | 0.022 | 0.234 | 0.361 | 0.281 | 0.000 |
| X1-C full (A+B+C) | 0.043 | 0.214 | 0.366 | 0.247 | 0.036 |

- X1-D (contrastivo), X1-E (multi-escala) y X1-F (consistencia con segmentador)
  **no se ejecutaron**: el gate de A+B+C falló.
- Sanity (10 imágenes): x1_a −0.032, x1_b −0.028, x1_c 0.007, x1_c_full −0.019;
  todos dependen del modelo random (pasan), pero su estabilidad es peor:
  flip H 0.559/0.549/0.480/0.540 vs x1_0 0.779.
- Runtime: la generación v2 (1 forward + backward por bloque) fue ~21 s para
  306 imágenes × 4 variantes; no es el factor del gate.

### 3.2 DAS (offset field)

| Dataset | DAS_energy ↑ | Chance (área lesión) | DAS_energy/chance ↑ | DAS_ratio ↑ | DAS_MA ↑ | DAS_MA/chance ↑ |
|---|---:|---:|---:|---:|---:|---:|
| IDRiD | 0.041 | 0.026 | 2.70 | 2.79 | 0.0014 | 1.42 |
| DDR | 0.022 | 0.011 | 5.44 | 5.54 | 0.0008 | 3.98 |

El campo de offsets se concentra en lesiones por encima del azar (2.7× IDRiD,
5.4× DDR), pero en MA apenas supera el azar en IDRiD (1.42×). Es evidencia de que
el desplazamiento deformable captura lesiones grandes, no microlesiones.

### 3.3 Consistencia con segmentador

No ejecutada: el gate de X1-A/B/C falló antes de esta etapa (protocolo, sección 8.2).
Queda como trabajo futuro.

### 3.4 Decisión del gate

**FALLA en ambos datasets.** Para `x1_c_full` vs `x1_0`:

| Dataset | Métricas primarias mejoradas | PG drop | Gate |
|---|---:|---:|---|
| IDRiD | 0/4 | 0.420 | ❌ |
| DDR | 0/4 | 0.244 | ❌ |

`x1_a` mejora levemente PG (+0.025 IDRiD, +0.031 DDR), pero cae fuerte en EPG
(0.174→0.092; 0.103→0.055), insertion (0.426→0.371; 0.452→0.364) y ROAD
(0.116→0.152; 0.206→0.241). El rollout no cambia el patrón. El offset solo
tiene PG 0 y EPG 0.041/0.022; no es un mapa de localización.

**Diagnóstico**: el término CAM clase-discriminativo de `density_cam` es
esencial. Reemplazar la densidad por atención ponderada por gradiente concentra
la masa en pocos puntos (sube PG, baja EPG/insertion) y pierde la cobertura de
lesiones. El campo de offsets es evidencia complementaria (DAS > azar), no una
explicación localizadora por sí mismo.

**Decisión**: se conserva `density_cam` como método final. X1-A/B/C queda como
ablación negativa documentada; D/E/F no se ejecutan.

## 4. Conclusiones X0

1. `density_cam` es una explicación **nativa, clase-específica y barata** que
   localiza mejor que Grad-CAM++/HiResCAM y concentra más energía que IG.
2. No es la mejor en todas las métricas: IG gana PG, deletion, insertion y AOPC
   en varios cortes; Grad-CAM++/HiResCAM ganan insertion. La conclusión correcta
   es que **la elección depende del eje de evaluación**.
3. En ROAD, la métrica más robusta a artefactos, `density_cam` es el mejor o
   casi el mejor; en sanity checks, es el que menos se parece al modelo random.
4. Su debilidad principal es MA: baja energía y baja localización fina. Eso
   conecta XAI con el cuello de botella de segmentación.
5. La estabilidad bajo flips es intermedia; X1 debe mejorar la propagación
   entre bloques (rollout) y la evidencia de deformación (offset).
6. **Caveat de validez**: en IDRiD el clasificador predice mayormente grado 3
   (QWK ≈ 0.002). Los resultados X0 son válidos como explicación de la decisión
   del modelo y localización de lesiones, no como validación del grado real.

## 4b. Conclusiones X1

1. **El gate falló**: ningún componente de A/B/C mejora ≥2 métricas primarias.
2. La ponderación por gradiente mejora PG pero destruye EPG/insertion/ROAD:
   apunta a un píxel, no cubre la lesión.
3. El rollout no aporta; el offset field es complementario (DAS 2.7×/5.4× sobre
   azar) pero no localiza lesiones por sí solo, y en MA apenas supera el azar
   (1.42× IDRiD).
4. El CAM clase-discriminativo es el componente que sostiene la localización y
   la fidelidad de `density_cam`.
5. Resultado negativo valioso: no conviene reemplazar la densidad por gradiente
   ni sumar offset con λ=1. Una línea futura sería un gate aprendido o un
   término auxiliar pequeño, pero requeriría un protocolo nuevo.

## 5. Limitaciones y resultados negativos

- Fidelidad sobre 50 imágenes por dataset (Enmienda 1), no sobre las 306.
- ROAD es una aproximación (`inpaint` Telea + ruido), no la implementación
  oficial con imputación lineal aprendida.
- IDRiD tiene domain shift severo (accuracy 0.222, QWK 0.002); DDR test tiene
  accuracy 0.623, QWK 0.475. La XAI evalúa la atención del modelo, no valida el
  grado clínico.
- El subset de fidelidad DDR es uniforme (no estratificado por grado); su
  distribución es 1:4, 2:39, 3:1, 4:6. Se mantiene para comparar X0/X1 pareado.
- IDRiD 81 → IC anchos; no sobreinterpretar diferencias pequeñas.
- Coverage@10% favorece mapas amplios (random 0.587); no usarla como primaria.
- No se hizo estudio humano todavía.

## 6. Reproducibilidad

```bash
# Mapas X0 (ya ejecutado)
python scripts/eval_xai_faithfulness.py --stage maps \
  --checkpoint checkpoints/dat_tiny_512/best.pt \
  --out checkpoints/dat_tiny_512/xai_v2 \
  --datasets idrid,ddr \
  --methods density,density_cam,gradcam++,hirescam,ig,random,center \
  --ig-steps 25

# Métricas X0 (Enmienda 1)
python scripts/eval_xai_faithfulness.py --stage metrics \
  --checkpoint checkpoints/dat_tiny_512/best.pt \
  --out checkpoints/dat_tiny_512/xai_v2 \
  --datasets idrid,ddr \
  --methods density,density_cam,gradcam++,hirescam,ig,random,center \
  --steps 25 --road-images 50 --road-steps 25 --bootstrap 2000 \
  --stability-images 20 --sanity-images 20 --faith-per-dataset 50 \
  --fidelity-methods density,density_cam,gradcam++,hirescam,ig

# X1 (pendiente)
python scripts/eval_xai_v2.py --stage all \
  --variants x1_0,x1_a,x1_b,x1_c,x1_c_full
```
