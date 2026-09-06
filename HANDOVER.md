# Handover — Estado del proyecto para próxima sesión

> **Fecha**: 2025-09-05 · **Branch**: `main` · **Últimos commits**: `00a3f29`, `8c898c8`, `fb86b05`
> **GPU**: RTX 4060 8GB · **Entorno**: `dat-ret` (Python 3.11, torch 2.13, timm 1.0.28) · **Modo actual**: build (puede hacer file changes + shell)

## 1. Qué está hecho y dónde están los números

| Componente | Checkpoint | Métrica clave | Ubicación |
|---|---|---|---|
| Clasificador puro | `checkpoints/dat_tiny_512/best.pt` (ep.16, QWK 0.8241) | QWK 0.824 / AUC 0.914 (val), 0.884 APTOS, 0.824 Messidor | `metrics.json` |
| Clasificador calibrado | `.../best_calibrated.pt` (T=0.599) | ECE 0.16→0.03 (val), 0.138→0.032 (Messidor) | `calibration_*.json` |
| Multi-tarea (pseudo) | `checkpoints/dat_tiny_multitask/best.pt` | QWK 0.817, Dice 0.13 | `metrics.json` |
| Patch EffNet (mejor seg) | `checkpoints/seg_efficientnet_patch/best.pt` | mDice 0.43 (MA 0.25, HE 0.38, EX 0.50, SE 0.59) | `eval_test.json` |
| Patch DAT | `checkpoints/seg_dat_patch/best.pt` | mDice 0.35 | `eval_test.json` |
| Joint real (512+256) | `checkpoints/joint_real/best.pt` (QWK 0.8226, Dice parche 0.94 inflado) | Dice full-image 0.05 → no sirve | `best.pt` (no evaluar como segmentador) |

**Deform-CAM**: `src/xai/deform_cam.py` (density, density_cam) + `src/xai/gradcam.py` (Grad-CAM++, IG). Validado en IDRiD 81: `xai_report.json` (density_cam 0.432/0.174).

## 2. Archivos clave y su rol

- **Modelo**: `src/models/{model,multitask,segmenter,fpn}.py` + `vendor/dat/` (v1, commit 797f187, window 8 para 512)
- **Datos**: `data/processed/{eyepacs,aptos,messidor}_512/` (512²), `seg_fullres/{ddr,idrid}/{train,test}` (full-res, .npy 4ch), `seg_fullres_train.csv` (437), `idrid_seg.csv` (81)
- **Scripts**: `train.py` (cls/multitask), `train_segmenter.py` (parches), `train_joint.py` (dual-res, con fix `rpe_table` interpolation), `eval_segmenter.py` (sliding-window), `eval_xai.py`, `calibrate.py`, `prepare_seg_data.py` (full-res con `TYPE_DIRS` separados para DDR/IDRiD)
- **Configs**: `segmenter_{dat,efficientnet}.yaml` (FocalDice 0.6/0.4), `dat_tiny_*.yaml`, `joint_real.yaml`
- **Docs**: `docs/FUNDAMENTOS_TEORICOS.md` (269 líneas), `docs/PLAN_JOINT_DAT.md`, `docs/REGISTRO_EXPERIMENTOS.md` (115 líneas, tablas completas), `REPORTE_TRABAJO.md` (301 líneas, gitignored), `PLAN_SEGMENTACION.md` (gitignored)
- **Entrega tutor**: `entrega_tutor/{clasificacion,explicabilidad,segmentacion}/` (12 MB, gitignored)

## 3. Bugs ya cazados (no repetir)

1. Window divisibilidad: 512→8, 384→12, 256→8
2. Leakage por paciente: StratifiedGroupKFold
3. Messidor `.JPG` vs `.jpg` + google-brain labels
4. Optimizer match `classifier` vs `cls_head`/`fpn`
5. Captum `internal_batch_size=1`
6. bf16 + backbone descongelado → loss 1200
7. IDRiD `1. Microaneurysms` / `EX`/`SE` sufijos
8. Albumentations mask → Tensor
9. DDR label `{name}.tif` vs IDRiD `{name}_MA.tif`
10. Joint rpe_table dual-res → interpolación bicúbica

## 4. Qué falta (orden sugerido)

1. **Fase 4 — ONNX + eficiencia**: exportar `dat_tiny_512` y `seg_efficientnet_patch` a ONNX, medir latencia CPU/GPU, FLOPs, escribir `docs/EFICIENCIA.md`. Estimación: 1 día.
2. **Fase 5 — Streamlit**: `app.py` con 3 paneles (grado + Deform-CAM + máscara). Estimación: 1-2 días.
3. **Opcional**: threshold tuning ordinal para QWK (gratis), o FGADR (1842 imgs) si se quiere más datos.

## 5. Comandos de verificación rápida (para la próxima sesión)

```bash
mamba activate dat-ret
# Clasificación externa
python scripts/evaluate.py --checkpoint checkpoints/dat_tiny_512/best.pt --csv data/aptos/train.csv --img-dir data/processed/aptos_512 --image-col id_code --label-col diagnosis
# Calibración
python scripts/calibrate.py --checkpoint checkpoints/dat_tiny_512/best.pt --csv data/splits/eyepacs_val.csv --img-dir data/processed/eyepacs_512 --method temp
# Segmentación por parches
python scripts/train_segmenter.py --config configs/segmenter_efficientnet.yaml  # 40 épocas, ~2.5h
python scripts/eval_segmenter.py --checkpoint checkpoints/seg_efficientnet_patch/best.pt --split test  # ~10 min
# Deform-CAM
python scripts/eval_xai.py --checkpoint checkpoints/dat_tiny_512/best.pt --out checkpoints/dat_tiny_512/xai
```

## 6. Estado de git

`main` está 7 commits ahead de `origin/main`. Sin cambios sin commitear salvo `docs/REGISTRO_EXPERIMENTOS.md` (M) y `.gitignore` (M) — commitear al inicio de la próxima sesión. `REPORTE_TRABAJO.md`, `PLAN_SEGMENTACION.md`, `entrega_tutor/`, `hpo_*.db`, `ppf/` están gitignored a propósito.

## 7. Notas para el tutor

La segmentación patch-based ya supera el baseline 0.13→0.43 (3.3×). El objetivo 0.65 de la propuesta era el techo SOTA incluso con supervisión total (DDFU-Net DDR 0.52). Con 437 imágenes, 0.43 es defendible y está documentado con ablación DAT vs EfficientNet.

> **Siguiente sesión**: arrancar leyendo `docs/REGISTRO_EXPERIMENTOS.md` (estado completo de los 15+ experimentos) y `REPORTE_TRABAJO.md` (resumen ejecutivo de 1 página para el tutor).
