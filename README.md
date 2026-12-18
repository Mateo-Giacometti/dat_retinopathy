# dat-retinopathy

**Deformable Attention Transformer para clasificación y segmentación explicable de retinopatía diabética.**

Tesis de grado — Mateo Giacometti, Ingeniería en IA, Universidad de San Andrés.

## Objetivo

Un sistema de análisis de fondo de ojo para screening de RD que combina:

1. **Clasificación** de severidad en 5 grados (0-4) con un DAT-Tiny @512.
2. **Segmentación** de lesiones (MA, HE, EX, SE) por parches 512² con EfficientNet-B2 + HR-FPN.
3. **Explicabilidad nativa** Deform-CAM a partir de los offsets/atención del DAT.

El sistema final usa modelos especializados: DAT para grado + Deform-CAM, y para la máscara el promedio de dos segmentadores EfficientNet-B2 + HR-FPN (R1 y E2, v2), más un calibrador Dirichlet para las probabilidades clínicas.

## Estado actual (2026-12-18)

- [x] **Fase 1 — Clasificación**: DAT-Tiny @512, QWK **0.824** (EyePACS val), 0.884 (APTOS), 0.824 (Messidor-2).
- [x] **Fase 2 — Explicabilidad**: Deform-CAM `density_cam`, Pointing Game **0.432** (IDRiD, n=81) vs Grad-CAM++ 0.198; IG 0.741.
- [x] **Fase 3 — Segmentación v2** (2026-12-18, rama `seg-v2-base`): sistema final = **promedio de R1 s42 y E2 s42** (EfficientNet-B2 + HR-FPN, parches 512, TTA de espejos; E2 lleva la retina a 2048 px de lado). Test DDR 225 + IDRiD 27, una sola evaluación con umbrales de val: **AUPR media 0.524** (IC 95% 0.476–0.562; MA 0.310 / HE 0.535 / EX 0.696 / SE 0.554), Dice agrupado 0.540. Supera a R1 solo por +0.060 (IC 0.046–0.072); contra E2 solo, +0.007 no concluyente. Elegido por validación cruzada (435 imágenes) y FROC, sin usar el test. Detalle: `docs/BITACORA_SEG_V2.md`.
  - **v1 (superada)**: HR-FPN 512 + TTA + thresholds, mDice test 0.5059. Tenía defectos de recorte, validación y métrica (D1–D8 en la bitácora) y el test se consultó muchas veces; no es comparable con v2.
- [x] **Calibración clínica**: Dirichlet final, ECE 0.020/0.044/0.040, QWK 0.815/0.900/0.827; umbral Bayes k=10, derivación por entropía y recalibración few-shot por centro.
- [x] **Domain adaptation IDRiD** (experimento): fine-tune 5-fold, QWK test 0.7567→**0.8665**, ECE calibrado 0.061; no reemplaza el modelo final EyePACS. Detalle: `docs/IDRID_FINETUNE.md`.
- [ ] **Fase 4** — ONNX + eficiencia (pendiente).
- [ ] **Fase 5** — Streamlit demo (pendiente).

Detalle: `HANDOVER.md`, `docs/BITACORA_SEG_V2.md`, `docs/BITACORA_CLASIFICACION.md`, `docs/REGISTRO_EXPERIMENTOS.md`, `docs/CALIBRACION.md`, `docs/ABLACION_DATOS.md`.

## Setup

```bash
mamba create -n dat-ret python=3.11 -y
mamba activate dat-ret
pip install -r requirements.txt
```

## Datos

```
data/
├── eyepacs/                 # 35.126 train + label 5 grados (Kaggle)
├── aptos/                   # 3.662 train (val externa)
├── messidor/                # 1.744 + labels google-brain/messidor2-dr-grades
├── ddr/                     # grading 13k; máscaras: 383 train / 225 test
├── idrid/                   # 81 con máscaras (54 train / 27 test) + grading
├── eophtha/                 # 442 (MA/EX) — descartado del train final
├── maples/                  # 109 train / 53 externa — descartado del final
├── diaretdb1/               # 28 train / 61 externa — descartado del final
├── tjdr/                    # 202 Topcon + 246 UWF; solo UWF en el final
├── retles/                  # 1593 Retinal-Lesions — descartado por ablación
├── processed/
│   ├── eyepacs_512/         # cache crop + CLAHE verde + 512 px
│   ├── aptos_512/
│   ├── messidor_512/
│   └── seg_fullres/<fuente>/{train,test}/{images,masks}   # máscaras .npy (4,H,W) [MA,HE,EX,SE]
├── splits/
│   ├── eyepacs_{train,val}.csv          # split por paciente, sin leakage
│   └── seg_fullres_{train,test}.csv     # test fijo DDR 225 + IDRiD 27
└── logits/                  # posteriors para calibración (gitignored, regenerable)
```

**Mezcla final de segmentación**: `ddr` 383 + `idrid` 54 + `tjdr_uwf` 246 = **683 train**. Test fijo: **252** (DDR 225 + IDRiD 27). El CSV de train tiene 3206 filas de 9 fuentes; el config final filtra las fuentes que la ablación descartó.

## Uso

```bash
# Preprocesar un dataset (idempotente)
python scripts/preprocess.py --csv <labels.csv> --img-dir <imgs> --in-ext .jpeg \
    --out-dir data/processed/<nombre>_512 --size 512 --workers 12

# Splits por paciente
python scripts/make_splits.py

# Clasificación (smoke test o run serio)
python train.py --config configs/dat_tiny_smoke.yaml
python train.py --config configs/dat_tiny_512.yaml

# Evaluar clasificación (aplica Dirichlet si el checkpoint lo trae)
python scripts/evaluate.py --checkpoint checkpoints/dat_tiny_512/best_calibrated_dirichlet.pt \
    --csv data/messidor/labels.csv --img-dir data/processed/messidor_512

# Pipeline de calibración/referral
python scripts/dump_logits.py --checkpoint checkpoints/dat_tiny_512/best.pt
python scripts/eval_posteriors.py --out checkpoints/calibration
python scripts/referral_analysis.py --out checkpoints/calibration
python scripts/bootstrap_ci.py --out checkpoints/calibration

# Segmentación v2: preparar datos, entrenar R1 y E2 (~1.5 h c/u en una RTX 4060) y fijar umbrales del sistema en val
python scripts/prepare_seg_v2.py
SEEDS="42" bash scripts/run_seg_v2.sh seg_v2_r1 seg_v2_e2
python scripts/eval_seg_v2.py --checkpoint checkpoints/seg_v2_r1_s42/best.pt \
    checkpoints/seg_v2_e2_s42/best.pt --out-dir checkpoints/seg_v2_sistema_r1e2
# El test ya se evaluó una vez (2026-12-18); el script se niega a repetirlo

# Explicabilidad (Deform-CAM vs Grad-CAM++ vs IG)
python scripts/eval_xai.py --checkpoint checkpoints/dat_tiny_512/best.pt \
    --out checkpoints/dat_tiny_512/xai
```

## Métricas

- **Clasificación**: QWK, AUC macro OVR, AUC "RD referible" (grado ≥2 vs <2), accuracy, sensibilidad/especificidad por clase, matriz de confusión.
- **Calibración**: NLL, NLL normalizada, Brier, sa-RPS, ECE (15 bins), reliability diagrams; IC bootstrap por paciente.
- **Referral**: sensibilidad/especificidad para umbrales de Bayes (k=5/10/20), riesgo-cobertura por entropía.
- **Segmentación (v2)**: AUPR agrupada por lesión (MA/HE/EX/SE) y su media (primaria); Dice agrupado, Dice en imágenes con la lesión, falsas alarmas en imágenes sin ella, sensibilidad y falsos positivos por lesión, y FROC. v1 usaba Dice/IoU por imagen y mDice.
- **Explicabilidad**: Pointing Game y Energy-Based Pointing Game.

## Notas técnicas

- **DAT no está en timm**: el backbone vive en `src/models/vendor/dat/` (código oficial v1, sin `natten`, solo `torch` + `einops` + `timm`). La atención deformable usa `F.grid_sample` (portable a torch 2.x).
- **Resolución**: la atención local exige feature maps divisibles por `window_size` (512→8, 384→12, 256→8). Las tablas de positional bias se interpolan al cargar los pesos (`load_pretrained`) y en dual-res se interpolan on-the-fly.
- **VRAM (RTX 4060 8 GB)**: DAT-Tiny @512 batch 4 + grad_accum 8 con AMP bf16 → ~4.5 GB.
- **Calibración**: Dirichlet ajustado en EyePACS val; `evaluate.py` lo aplica automáticamente si el checkpoint trae `dirichlet_coef_`. Temperature scaling se conserva como baseline.
- **TTA/umbrales (v2)**: `eval_seg_v2.py` promedia flips H/V/HV y, con varios `--checkpoint`, las probabilidades de cada modelo; ajusta un umbral por lesión en val (máximo Dice agrupado) y lo aplica igual en test (`p_c >= t_c`). En v1 (`eval_segmenter.py`, `tune_seg_thresholds.py`) el ajuste y la aplicación usaban reglas distintas.
- **Limitación principal**: MA (3-8 px) es el cuello de la segmentación (AUPR test 0.310; con 1 falso positivo por imagen se detecta ~26% de los MA en la CV); más datos sin coherencia de anotación degradan (ver ablación A3-A8). E3 (two-stage de candidatos MA con classifier/refiner) quedó negativo: no superó el base en val y no se llevó a test; ver `docs/E3_MA_TWO_STAGE.md`.
