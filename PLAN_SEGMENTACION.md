# PLAN EXHAUSTIVO — Segmentación de lesiones de alto rendimiento
## DAT-Retinopathy — Fase S (post-evaluación multi-tarea)

> **Objetivo**: llevar Dice de 0.13 (actual, multi-tarea + pseudo-máscaras) a **0.4-0.6** (SOTA DDR 0.52 / IDRiD 0.70) sin romper clasificación (QWK 0.82) ni explicabilidad (Deform-CAM).
> **Lectura**: ~15 min. Ejecución: ~1 día (S1 20 min + S2 2-3 h + S3 30 min).

---

## 0. DIAGNÓSTICO (por qué 0.13, con números)

| # | Causa raíz | Magnitud | Evidencia |
|---|---|---|---|
| 1 | **Resolución 512² full-image**: microaneurisma = 3-8 px, invisible tras bottleneck 16×16 del DAT | Full-image Dice=0 en MA | Patch 256² → Dice 0.77 (Int. J. Retina 2026, N=100) |
| 2 | **Pseudo-máscaras = blobs de atención**, no píxeles de lesión | Supervisión espacialmente incorrecta | Gondal 2017: CAM no detecta puntos pequeños (heatmaps gruesos) |
| 3 | **Dice loss puro** en desbalance extremo (<0.5% píxeles lesión) | Colapsa a sub-predicción 3.6× | Andersen 2020: weighted-CE > Dice para MA |
| 4 | **Sigmoid bimodal** (0 o 1), 0.72% predicho vs 2.6% real | Baja cobertura | Nuestro análisis `pred_frac/gt_frac por cuartil` |
| 5 | **Backbone de clasificación** (GAP), no de detalle | Features gruesas | HRDecoder: CNNs > transformers para detalle fino local |

**Clasificación ya cumple** (QWK 0.824). La mejora de clasificación a 0.85-0.88 (MSE/CORAL, Huang 2023) queda **fuera de scope** por decisión del usuario ("Solo segmentación").

---

## 1. ARQUITECTURA DE LA SOLUCIÓN

```
DDR train 383  ┐
IDRiD train 54 ┘─► S1: crop+CLAHE full-res ─► S2: parches 256² on-the-fly (lesion-centered, 70/30)
                                                  │
                         ┌─ E1: DAT-Tiny (ImageNet) ─┐
                         │  + FPN (96,192,384,768)    │
PatchDataset ────────────┤  + Focal+Dice 60/40        ├─► S3: sliding-window 256 stride128
                         │  (tesis, single-model)    │   sobre imagen full-res → mapa completo
                         ├─ E2: DAT fresco ImageNet ─┤   Dice/IoU/AUPR por clase
                         │  + FPN (todo entrenable)  │
                         └─ E3: EfficientNet-B2 ─────┘
                              + FPN (24,48,120,352)     (fallback probado, SMP SOTA)
```

- **Reuso**: `src/models/fpn.py` parametrizado a `n_classes=5` (bg,MA,HE,EX,SE). `FPNHead` ya sube a `feats[0]×4 = 256²`.
- **Encoder swappable**: `src/models/segmenter.py` con `DATExtractor` (hooks sobre 4 stages, window 8 ✓ divide 64,32,16,8) y `EffNetExtractor` (`timm` features_only out_indices 1..4).
- **Loss**: `FocalDiceLoss(n_classes=5, dice_weight=0.6, focal_weight=0.4, gamma=2.0)` (proporción de Multi-Res Stem 2026).
- **Inferencia**: `eval_segmenter.py` promedia probabilidades softmax de ventanas solapadas → `argmax` → Dice vs GT full-res.

**Árbol de decisión**:
| Experimento | Encoder | Backbone | Esperado | Si falla (<0.2) → |
|---|---|---|---|---|
| **E1** | DAT multitask (congelado) | 512-cls | 0.2-0.35 | Features de clasificación no sirven → E2 |
| **E2** | DAT fresco (ImageNet, entrenable) | imgnet | 0.35-0.55 | DAT no captura microlesiones → E3 |
| **E3** | EfficientNet-B2 (entrenable) | imgnet | **0.4-0.6** | Fallback probado |

Se reportan los 3 en tabla de ablación de la tesis; se elige el mejor para el producto.

---

## 2. DATOS — FASE S1 (full-res, no 512)

### 2.1 Fuentes originales (verificado en disco)

| Dataset | Train imágenes | Test imágenes | Resolución | Máscaras |
|---|---|---|---|---|
| DDR `lesion_segmentation` | 383 (`train/image/*.jpg`) | 225 (`test/image/*.jpg`) | 1728×2592 var. | `train/label/{MA,HE,EX,SE}/*.tif`, `test/...` (608 tot.) |
| IDRiD `A. Segmentation` | 54 (`1. Original Images/a. Training Set/IDRiD_XX.jpg`) | 27 (`b. Testing Set/IDRiD_XX.jpg`) | 2848×4288 | `2. All Segmentation Groundtruths/.../{1. Microaneurysms, 2. Haemorrhages, 3. Hard Exudates, 4. Soft Exudates}/IDRiD_XX_{MA,HE,EX,SE}.tif` — **SE escaso: 40/81** |

`HE` vs `EX`/`SE`: Hard Exudates = `EX.tif`, Soft = `SE.tif` (NO `EXD/EXS`). Carpetas con prefijo numérico.

### 2.2 Script `scripts/prepare_seg_data.py` (YA ESCRITO, verificar)

```
Para cada imagen (DDR + IDRiD, train y test = 689 tot.):
  raw img (full-res) + raw masks (full-res, mismo tamaño)
  → crop_black_borders(img) → box (x0,y0,x1,y1)
  → img_cropped = img[box] → apply_clahe_green → guardar JPG en
    data/processed/seg_fullres/{ddr,idrid}/{train,test}/images/{name}.jpg  (tamaño variable, ~1300×2200 DDR, ~2700×4200 IDRiD)
  → cada máscara: m[y0:y1, x0:x1] (MISMA box) → (m>0).astype uint8
  → apilar (4, Hc, Wc) → np.save(.../masks/{name}.npy, arr)
Escribir: data/splits/seg_fullres_{train,test}.csv (image,dataset)
```

**Verificación S1**: `ls seg_fullres/ddr/train/images | wc -l` == 383, `seg_fullres/idrid/train` == 54. Cargar un `.npy` y verificar `any(axis 0).mean() > 0` para imágenes con lesión. Visualizar 2 parches de ejemplo.

### 2.3 PatchDataset `src/data/patch_dataset.py` (YA ESCRITO)

```
PatchDataset(pairs=[{img_path, mask_path}], patch_size=256, patches_per_image=12,
             lesion_prob=0.70, transform, n_classes=5, seed=42)
  __len__ = n_images * patches_per_image   (~437*12=5244)
  En __init__: para cada imagen, cargar su .npy, union=m.any(0), argwhere(union),
               subsamplear a ~500 pts, guardar en _lesion_coords (dict).
  __getitem__(idx):
    pair = pairs[idx // patches_per_image]
    cargar img full-res + masks (4,H,W) npy
    con prob lesion_prob: muestrear coordenada de lesion + jitter ±85, centrar parche ahí (clamp a bordes)
    si no: crop aleatorio
    extraer patch 256² de img y de las 4 masks
    target = argmax([bg, MA, HE, EX, SE]) donde bg=(sum==0), prioridad MA>HE>EX>SE
    transform(image=patch, mask=target)  # albumentations, mask con nearest
```

**Transform de entrenamiento** (`get_patch_transforms` en `train_segmenter.py`):
```python
A.HorizontalFlip(0.5), A.VerticalFlip(0.5), A.RandomRotate90(0.5),
A.RandomBrightnessContrast(0.2,0.2,0.5), A.Normalize(IMAGENET), ToTensorV2()
```
Sin `Resize` (patch ya es 256²). `mask` se transforma con nearest automáticamente.

---

## 3. MODELO — FASE S2

### 3.1 Archivos

| Archivo | Estado | Notas |
|---|---|---|
| `src/models/fpn.py` | **Modificado** | `FPNHead(n_classes=5)` parametrizado; laterals/smooth len dinámico |
| `src/models/losses.py` | **Modificado** | `DiceLoss(mode='binary'|'multiclass')` + `FocalDiceLoss(n_classes, 0.6/0.4, gamma=2)` |
| `src/models/segmenter.py` | **Nuevo** | `DATExtractor`, `EffNetExtractor`, `Segmenter(encoder, n_classes, fpn_channels)` |
| `src/data/patch_dataset.py` | **Nuevo** | Ver §2.3 |
| `scripts/train_segmenter.py` | **Nuevo** | Ver §3.2 |
| `scripts/eval_segmenter.py` | **Nuevo** | Sliding-window, métricas por clase |
| `configs/segmenter_{dat,efficientnet}.yaml` | **Nuevo** | Ver §3.3 |

### 3.2 `train_segmenter.py` — hiperparámetros

```yaml
data: {seg_root: data/processed/seg_fullres, patch_size: 256, patches_per_image: 12,
       lesion_prob: 0.70, num_workers: 8}
model: {encoder: dat_tiny|efficientnet_b2, n_classes: 5, fpn_channels: 128,
        dat_pretrained: checkpoints/pretrained/dat_tiny_in1k_224.pth}
train: {epochs: 40, batch_size: 16, lr: 3.0e-4, weight_decay: 1e-4, warmup_epochs: 2,
        amp: true, early_stop_patience: 8, grad_clip: 1.0, dice_weight: 0.6, focal_weight: 0.4}
```

- Optimizador AdamW, scheduler CosineAnnealingLR.
- **Verificación S2**: epoch 1 val mDice > 0.1 (ya supera al multitask 0.13 en la primera época = señal de aprendizaje).

### 3.3 Configs

Dos archivos, idénticos salvo `encoder`:
- `segmenter_dat.yaml` → `encoder: dat_tiny` (DAT-Tiny ImageNet)
- `segmenter_efficientnet.yaml` → `encoder: efficientnet_b2`

---

## 4. EVALUACIÓN — FASE S3

`eval_segmenter.py --checkpoint checkpoints/seg_*/best.pt --split test --patch-size 256 --stride 128`

Para cada imagen full-res de test (DDR 225 + IDRiD 27):
```
ventanas 256² stride 128 → batch 16 → probs softmax [5,H,W] por ventana
→ acumular en mapa full-res (promedio en solapados) → argmax [H,W]
→ vs GT (4,H,W) npy → Dice/IoU/AUPR por clase (MA,HE,EX,SE) + media (mDice/mIoU/mAUPR)
```
Reportar tabla:

| Encoder | mDice | Dice MA | Dice HE | Dice EX | Dice SE | mIoU | mAUPR |
|---|---|---|---|---|---|---|---|
| DAT-Tiny + FPN | | | | | | | |
| EfficientNet-B2 + FPN | | | | | | | |

**Criterio de éxito**:
- Mínimo: mDice ≥ 0.35 en DDR test (3× mejora)
- Objetivo: 0.4-0.6 (rango SOTA: DDFU-Net DDR 0.52 / IDRiD 0.70)

---

## 5. PITFALLS — NO REPETIR (9 bugs ya cazados)

| # | Síntoma | Causa | Fix exacto |
|---|---|---|---|
| 1 | einops explode en DAT | `img_size/4` no divisible por `window_size` | 256→win 8 (64/8=8, 32/8=4, 16/8=2, 8/8=1) ✓ |
| 2 | Máscaras desalineadas | imagen y máscara con resize distinto | **Misma crop box** en ambas (ver §2.2) |
| 3 | 690 imgs sin match Messidor | `.JPG` vs `.jpg` | normalizar solo la extensión |
| 4 | Carpeta `Microaneurysms` no existe | prefijo numérico `1. Microaneurysms` | `TYPE_DIRS = {'MA': '1. Microaneurysms', ...}` |
| 5 | Sufijo `EXD/EXS` no existe | real es `EX`/`SE`, SE escaso (40/81) | `SUFFIX = {'EX':'EX','SE':'SE'}` + `if not exists: continue` |
| 6 | OOM en Integrated Gradients | Captum batchiza n_steps | `internal_batch_size=1` |
| 7 | QWK colapsó a 0.08 | `optimizer` match `'classifier'` capturaba todo el backbone | match exacto `cls_head`/`fpn` |
| 8 | PatchDataset reusa `random` global | workers fork comparten estado | `random.Random(seed)` + `randrange` por instancia |
| 9 | Albumentations mask ya es Tensor | `ToTensorV2` convierte mask | `if torch.is_tensor(m): return m.float()` |
| 10 | Con densecrf PyPI no compila | falta Cython build | `pip install git+https://github.com/lucasb-eyer/pydensecrf.git` |

---

## 6. COMANDOS (para el implementador)

```bash
PY=/home/mateo/miniconda3/envs/dat-ret/bin/python

# S1 — preparar full-res + verificar (20 min)
$PY scripts/prepare_seg_data.py
ls data/processed/seg_fullres/ddr/train/images | wc -l   # 383
ls data/processed/seg_fullres/idrid/train/images | wc -l # 54

# S2 — entrenar (2-3 h c/u, parches baratos: 5244 parches/época, ~330 batches)
$PY scripts/train_segmenter.py --config configs/segmenter_dat.yaml
$PY scripts/train_segmenter.py --config configs/segmenter_efficientnet.yaml

# S3 — evaluar (sliding-window, ~6 min)
$PY scripts/eval_segmenter.py --checkpoint checkpoints/seg_dat_patch/best.pt --split test
$PY scripts/eval_segmenter.py --checkpoint checkpoints/seg_efficientnet_patch/best.pt --split test
tensorboard --logdir runs/
```

---

## 7. VERIFICACIÓN POR FASE

| Fase | Check | Esperado |
|---|---|---|
| S1 fin | `seg_fullres/ddr/train/masks/*.npy` existe (383) y `any(axis0).mean()` > 0 en imgs con lesión | 383 train, 225 test, 54/27 IDRiD |
| S1 fin | Visualizar 2 parches 256 con overlay de máscara | Parches centrados en lesión visibles |
| S2 epoch 1 | val mDice > 0.1 | Supera al multitask (0.13) |
| S3 fin | Tabla por clase sin clase con Dice = 0 | Ninguna lesión completamente fallida |

---

## 8. DECISIÓN TOMADA (scope = solo segmentación)

Clasificación: fuera de scope (ya cumple 0.82; el único quick-win gratis es threshold tuning ordinal, anotado como opcional). Todo el presupuesto de GPU se destina a **segmentación por parches**.

## 9. ESTIMACIÓN

S1 20 min + S2 2-3 h (2 encoders, parches baratos: 256², batch 16) + S3 30 min + S4 (commit/docs) 30 min ≈ **medio día de trabajo + ~3 h GPU**.
