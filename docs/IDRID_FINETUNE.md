# IDRiD fine-tune — clasificador

## Objetivo

Medir si un fine-tune del clasificador DAT-Tiny con el split oficial de
IDRiD Disease Grading mejora la adaptación al dominio IDRiD, sin reemplazar el
modelo final entrenado en EyePACS.

- Train oficial: 413 imágenes.
- Test oficial: 103 imágenes.
- Test evaluado una sola vez para la estrategia elegida; selección por 5-fold
  CV sobre train.

## Datos y protocolo

| Split | n | Grados [0,1,2,3,4] |
|---|---:|---|
| Train | 413 | [134, 20, 136, 74, 49] |
| Test | 103 | [34, 5, 32, 19, 13] |

- Train y test comparten nombres (`IDRiD_001`, etc.) pero son imágenes
  distintas. Se guardaron en directorios separados:
  `data/processed/idrid_cls_512/train` y `.../test`.
- Preprocesamiento: crop de bordes negros + resize 512 + CLAHE verde + JPEG q90,
  igual que EyePACS.
- 5 folds estratificados sobre train (`data/splits/idrid_cls_folds.csv`).
- El benchmark XAI de 81 imágenes no se usó para este fine-tune ni se
  reentrenó XAI; los resultados XAI zero-shot quedan separados.

## Baseline zero-shot

| Checkpoint | QWK | Accuracy | AUC macro | AUC referible | ECE |
|---|---:|---:|---:|---:|---:|
| `best.pt` | 0.7377 | 0.5728 | 0.8773 | 0.9463 | 0.1230 |
| `best_calibrated_dirichlet.pt` | **0.7567** | **0.6893** | **0.8904** | **0.9455** | **0.1127** |

El QWK zero-shot sobre el test oficial de grading es 0.7567. Sobre las fotos de
segmentación/XAI se había reportado −0.045, pero era un error de etiquetas: con el
grado correcto es 0.472 (59 fotos). Los dos valores no son comparables entre sí,
porque esas 59 no incluyen grados 0 ni 1.

## Fine-tune 5-fold

| Estrategia | Params entrenables | QWK CV medio ± std | AUC CV | AUC ref CV | ECE OOF cal |
|---|---:|---:|---:|---:|---:|
| LP (head) | 0.004M | 0.8874 ± 0.0178 | 0.9303 | 0.9920 | 0.048 |
| PART (última etapa + head) | 15.4M | 0.8904 ± 0.0206 | 0.9299 | 0.9919 | 0.041 |
| **FULL** | 27.7M | **0.9095 ± 0.0202** | **0.9377** | **0.9943** | **0.063** |

Selección: **FULL** por mayor QWK medio de CV (regla pre-registrada).
Temperatura OOF: **T = 0.610**.

## Test final — ensemble de 5 folds FULL

| Métrica | Raw | Calibrado (T=0.610) |
|---|---:|---:|
| QWK | **0.8665** | **0.8665** |
| Accuracy | 0.7379 | 0.7379 |
| AUC macro | 0.9203 | 0.9222 |
| AUC referible | 0.9591 | 0.9611 |
| ECE | 0.1153 | **0.0611** |
| Brier | 0.4031 | 0.3810 |

Sensibilidad por grado [0,1,2,3,4]:
`[0.912, 0.200, 0.750, 0.474, 0.846]`.
La clase 1 tiene solo 5 imágenes en test; su sensibilidad 0.20 es una
limitación muestral, no una conclusión estable. La sensibilidad de grado 3
bajó frente al zero-shot (0.790→0.474): la mejora de QWK es global, no
uniforme por grado; hay que reportarlo como trade-off clínico.

### Bootstrap pareado (2000 réplicas, por imagen)

| Comparación | ΔQWK | IC95% | P(mejora) |
|---|---:|---:|---:|
| FULL ensemble vs zero-shot calibrado | **+0.1118** | [0.0094, 0.2276] | 0.984 |

QWK IC95%:
- zero-shot calibrado: [0.6290, 0.8525]
- FULL ensemble: [0.7883, 0.9222]

## Conclusión

El fine-tune **sí mejora la adaptación a IDRiD** en el test oficial:
QWK 0.7567 → 0.8665, accuracy 0.689 → 0.738, AUC macro 0.8907 → 0.9203,
con ECE calibrado 0.061.

No se adopta como modelo final del sistema: es un experimento de domain
adaptation sobre IDRiD, no una mejora de la generalización a EyePACS/APTOS/
Messidor. El modelo final de tesis sigue siendo `dat_tiny_512` entrenado en
EyePACS.

XAI: no se reentrenó Deform-CAM con este modelo. El benchmark XAI de 81
imágenes se solapa con IDRiD grading y reutilizarlo sin exclusión introduciría
fuga; los resultados XAI zero-shot existentes se mantienen.

## Artefactos

- `scripts/prepare_idrid_cls.py`
- `scripts/finetune_idrid_cls.py`
- `scripts/eval_idrid_bootstrap.py`
- `checkpoints/idrid_ft/baseline*/eval_idrid_cls_test.json`
- `checkpoints/idrid_ft/cv_{lp,part,full}.json`
- `checkpoints/idrid_ft/full/fold{0..4}.pt`
- `checkpoints/idrid_ft/test_full.json`
- `checkpoints/idrid_ft/test_full_logits.npz`
- `checkpoints/idrid_ft/bootstrap_idrid.json`

## Reproducir

```bash
python scripts/prepare_idrid_cls.py
python scripts/evaluate.py --checkpoint checkpoints/dat_tiny_512/best_calibrated_dirichlet.pt \
  --csv data/splits/idrid_cls_test.csv --img-dir data/processed/idrid_cls_512/test \
  --out checkpoints/idrid_ft/baseline_calibrated
python scripts/finetune_idrid_cls.py --mode cv --strategy full --epochs 20
python scripts/finetune_idrid_cls.py --mode test --strategy full
python scripts/eval_idrid_bootstrap.py
```
