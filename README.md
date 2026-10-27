# dat-retinopathy

**Deformable Attention Transformer para clasificación y segmentación explicable de retinopatía diabética.**

Tesis de grado — Mateo Giacometti, Ingeniería en IA, Universidad de San Andrés.

## Objetivo

Un sistema de análisis de fondo de ojo para screening de RD que combina:

1. **Clasificación** de severidad en 5 grados (0-4) con un DAT-Tiny @512.
2. **Segmentación** de lesiones (MA, HE, EX, SE) por parches 256² + FPN.
3. **Explicabilidad nativa** Deform-CAM a partir de los offsets/atención del DAT.

El sistema final usa dos modelos especializados (DAT para grado + Deform-CAM, EfficientNet-B2 para máscara), más un calibrador Dirichlet para las probabilidades clínicas.

## Estado actual (2026-10-22)

- [x] **Fase 1 — Clasificación**: DAT-Tiny @512, QWK **0.824** (EyePACS val), 0.884 (APTOS), 0.824 (Messidor-2).
- [x] **Fase 2 — Explicabilidad**: Deform-CAM `density_cam`, Pointing Game **0.432** (0.491 en RD≥1) vs Grad-CAM++ 0.198; IG 0.741.
- [x] **Fase 3 — Segmentación**: parches 256²; **HR-FPN 512 + TTA + thresholds = mDice test 0.5059** (MA 0.336 / HE 0.354 / EX 0.551 / SE 0.784). Baseline honesto A2_val 0.4255; el 0.4814 histórico usó test para early stopping y quedó superseded. Ablación A1-A8 y O1-O5 documentadas.
- [x] **Calibración clínica**: Dirichlet final, ECE 0.020/0.044/0.040, QWK 0.815/0.900/0.827; umbral Bayes k=10, derivación por entropía y recalibración few-shot por centro.
- [x] **Domain adaptation IDRiD** (experimento): fine-tune 5-fold, QWK test 0.7567→**0.8665**, ECE calibrado 0.061; no reemplaza el modelo final EyePACS. Detalle: `docs/IDRID_FINETUNE.md`.
- [ ] **Fase 4** — ONNX + eficiencia (pendiente).
- [ ] **Fase 5** — Streamlit demo (pendiente).

Detalle: `HANDOVER.md`, `docs/REGISTRO_EXPERIMENTOS.md`, `docs/CALIBRACION.md`, `docs/ABLACION_DATOS.md`.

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

# Segmentación: reentrenar el final (~3-4 h) y evaluar con TTA
python scripts/train_segmenter.py --config configs/segmenter_abl_A2.yaml
python scripts/eval_segmenter.py --checkpoint checkpoints/seg_abl_A2/best.pt --split test --tta

# Validación externa de segmentación
python scripts/eval_segmenter.py --checkpoint checkpoints/seg_abl_A2/best.pt --split test \
    --datasets maples,diaretdb1,tjdr,tjdr_uwf --tta --out checkpoints/seg_abl_A2/eval_external_tta.json

# Explicabilidad (Deform-CAM vs Grad-CAM++ vs IG)
python scripts/eval_xai.py --checkpoint checkpoints/dat_tiny_512/best.pt \
    --out checkpoints/dat_tiny_512/xai
```

## Métricas

- **Clasificación**: QWK, AUC macro OVR, AUC "RD referible" (grado ≥2 vs <2), accuracy, sensibilidad/especificidad por clase, matriz de confusión.
- **Calibración**: NLL, NLL normalizada, Brier, sa-RPS, ECE (15 bins), reliability diagrams; IC bootstrap por paciente.
- **Referral**: sensibilidad/especificidad para umbrales de Bayes (k=5/10/20), riesgo-cobertura por entropía.
- **Segmentación**: Dice, IoU y AUPR por lesión (MA/HE/EX/SE) y mDice.
- **Explicabilidad**: Pointing Game y Energy-Based Pointing Game.

## Notas técnicas

- **DAT no está en timm**: el backbone vive en `src/models/vendor/dat/` (código oficial v1, sin `natten`, solo `torch` + `einops` + `timm`). La atención deformable usa `F.grid_sample` (portable a torch 2.x).
- **Resolución**: la atención local exige feature maps divisibles por `window_size` (512→8, 384→12, 256→8). Las tablas de positional bias se interpolan al cargar los pesos (`load_pretrained`) y en dual-res se interpolan on-the-fly.
- **VRAM (RTX 4060 8 GB)**: DAT-Tiny @512 batch 4 + grad_accum 8 con AMP bf16 → ~4.5 GB.
- **Calibración**: Dirichlet ajustado en EyePACS val; `evaluate.py` lo aplica automáticamente si el checkpoint trae `dirichlet_coef_`. Temperature scaling se conserva como baseline.
- **TTA/thresholds**: `eval_segmenter.py --tta` promedia flips H/V/HV; `tune_seg_thresholds.py` ajusta umbrales por clase en val. A2_val+thresholds 0.4255; HR-FPN 512 + TTA + thresholds **0.5059**.
- **Limitación principal**: MA (3-8 px) es el cuello de la segmentación; más datos sin coherencia de anotación degradan (ver ablación A3-A8). E3 (two-stage de candidatos MA con classifier/refiner) quedó negativo: no superó el base en val y no se llevó a test; ver `docs/E3_MA_TWO_STAGE.md`.
