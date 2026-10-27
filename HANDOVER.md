# Handover — Estado del proyecto para próxima sesión

> **Última actualización**: 2026-10-22 · **Branch**: `main` · **HEAD**: ver `git log` (cierre X0-bis)
> **GPU**: RTX 4060 8GB · **Entorno**: `dat-ret` (Python 3.11, torch 2.13, timm 1.0.28) · **Modo**: build
> **Nota**: este archivo reemplaza el handover del 2025-09-05 (desactualizado). El detalle experimental completo está en `docs/REGISTRO_EXPERIMENTOS.md`, `docs/CALIBRACION.md` y `docs/ABLACION_DATOS.md`.

## 1. Qué está hecho y dónde están los números

| Componente | Artefacto | Métrica clave | Ubicación |
|---|---|---|---|
| Clasificación DAT-Tiny @512 | `checkpoints/dat_tiny_512/best.pt` (ep.16) | QWK **0.8241**, AUC macro 0.914, AUC ref 0.950 (EyePACS val); QWK 0.884 APTOS, 0.824 Messidor-2 | `metrics.json` |
| Calibración final (Dirichlet) | `checkpoints/dat_tiny_512/best_calibrated_dirichlet.pt` | QWK 0.815 / **0.900** / 0.827; ECE **0.020 / 0.044 / 0.040**; Brier 0.218/0.356/0.321 (val/APTOS/Messidor) | `docs/CALIBRACION.md`, `checkpoints/calibration/` |
| Referral clínico | Bayes k=10 (P(ref)>0.091) + entropía top-15% | sens ref **0.904 / 0.999 / 0.985**; QWK con cobertura 85%: 0.833/0.930/0.874 | `referral_report.json` |
| Rigor estadístico | bootstrap por paciente (2000 réplicas) | QWK IC95% 0.815 [0.787,0.841] / 0.900 [0.891,0.908] / 0.827 [0.803,0.848]; ΔAUC<10pp PASS 4/4 | `checkpoints/calibration/bootstrap_report.json` |
| Deform-CAM (X0) | `checkpoints/dat_tiny_512/xai_v2/` | `density_cam` PG **0.432** / EPG **0.174** (IDRiD), PG 0.280 / EPG 0.103 (DDR); ROAD 0.119 / 0.207; IG PG 0.741/0.524 | `x0_report.json` |
| Validez XAI | — | IDRiD accuracy **0.284** / QWK **−0.045** (domain shift); DDR 0.623 / 0.475; caveat central en `docs/XAI_EVALUACION.md` | `x0_report.json`, `x0_bis_report.json` |
| XAI causal/consistencia | `checkpoints/dat_tiny_512/xai_v2/` | X2: borrar lesiones ΔP 0.286/0.078 vs random 0.009/0.001; X3: concordancia baja con segmentador | `x2_causal_report.json`, `x3_consistency_report.json` |
| Deform-CAM v2 (X1) | `checkpoints/dat_tiny_512/xai_v2/` | A/B/C **no superan** a `density_cam`: gate 0/4 ambos datasets; se conserva `density_cam` | `x1_report.json`, `x1_gate.json` |
| X0-bis | `checkpoints/dat_tiny_512/xai_v2/` | DDR primario para fidelidad a la decisión; IDRiD RD≥1 stress test; IDRiD correct (23) exploratorio | `x0_bis_report.json`, `x0_gt_report.json` |
| Segmentación final | `checkpoints/seg_hrfpn_512/best.pt` + TTA + thresholds | mDice test **0.5059** (MA 0.336 / HE 0.354 / EX 0.551 / SE 0.784); 384 daba 0.4862; baseline honesto A2_val 0.4255 | `checkpoints/seg_hrfpn_512/eval_test_tta_thr.json` |
| IDRiD fine-tune (domain adaptation) | `checkpoints/idrid_ft/full/fold{0..4}.pt` | QWK test 0.7567→**0.8665**; acc 0.689→0.738; AUC 0.8907→0.9203; ECE cal 0.061 | `docs/IDRID_FINETUNE.md` |
| Segmentador DAT (ablación) | `checkpoints/seg_dat_patch/best.pt` | mDice test 0.348; HPO DAT 0.3788 val | `eval_test.json` |
| Multi-tarea pseudo-máscaras | `checkpoints/dat_tiny_multitask/best.pt` | QWK 0.817; Dice 0.127 | `metrics.json` |
| Joint DAT dual-res (512+256) | `checkpoints/joint_real/best.pt` | QWK 0.8226; Dice full-image 0.05 → **ablación negativa** | `best.pt` (no usar como segmentador) |

**Nota de validez**: el baseline honesto de segmentación es 0.4089 (A2_val, selección con val real); el 0.4814 histórico usó test para early stopping y quedó superseded.

**Mezcla final de segmentación (A2)**: `ddr` 383 + `idrid` 54 + `tjdr_uwf` 246 = **683 train**. Test fijo: `ddr` 225 + `idrid` 27 = **252**. El CSV `seg_fullres_train.csv` tiene 3206 filas de 9 fuentes; las fuentes descartadas por ablación siguen en disco pero **no** entran al train final (el config `segmenter_abl_A2.yaml` filtra `datasets`).

## 2. Archivos clave y su rol

- **Modelo**: `src/models/{model,multitask,segmenter,fpn,losses}.py` + `vendor/dat/` (v1, commit 797f187; window 8 para 512, 12 para 384; `rpe_table` con interpolación bicúbica para dual-res).
- **Datos**: `data/processed/{eyepacs,aptos,messidor}_512/` (512²); `data/processed/seg_fullres/<fuente>/{train,test}/{images,masks}` con `.npy` `(4,H,W)` uint8 en orden **[MA,HE,EX,SE]**; `data/splits/seg_fullres_{train,test}.csv`; `data/logits/*.npz` (gitignored).
- **Entrenamiento/eval**: `train.py` (clasificación/multitarea), `scripts/train_segmenter.py` (parches, pares desde CSV + filtro `data.datasets`), `scripts/eval_segmenter.py` (`--tta`, `--datasets`), `scripts/train_joint.py` (dual-res), `scripts/evaluate.py`.
- **XAI**: `src/xai/{deform_cam.py,deform_cam_v2.py,gradcam.py,faithfulness.py,calibration.py}`; `scripts/{eval_xai.py,eval_xai_faithfulness.py,eval_xai_v2.py,eval_xai_das.py,eval_xai_gate.py}`; reportes en `checkpoints/dat_tiny_512/xai_v2/` (gitignored).
- **Calibración/referral**: `scripts/dump_logits.py` → `eval_posteriors.py` → `save_calibrated.py`; `referral_analysis.py`, `domain_recalibration.py`, `bootstrap_ci.py`.
- **Preparación de datos**: `scripts/prepare_{seg_data,idrid,ddr,eophtha,maples,diaretdb1,tjdr,retles}.py`, `qc_overlays.py`.
- **Ablaciones**: `configs/segmenter_abl_{A1..A8,O1..O3,O5}.yaml`, `scripts/run_ablation.sh`, `run_ablation_resume.sh`, `run_opt.sh`.
- **Configs**: `dat_tiny_512.yaml` (clasificador final), `segmenter_abl_A2.yaml` (segmentador final), `segmenter_dat.yaml`, `joint_real.yaml`, `hpo_best_full.yaml`.
- **Docs**: `docs/REGISTRO_EXPERIMENTOS.md`, `docs/CALIBRACION.md`, `docs/ABLACION_DATOS.md`, `docs/FUNDAMENTOS_TEORICOS.md`, `docs/PLAN_JOINT_DAT.md`, `docs/XAI_PROTOCOLO.md`, `docs/XAI_EVALUACION.md`. `REPORTE_TRABAJO.md` y `PLAN_SEGMENTACION.md` están gitignored.
- **Entrega tutor**: `entrega_tutor/{clasificacion,explicabilidad,segmentacion}/` (12 MB, gitignored).

## 3. Decisiones y hallazgos (para no repetir)

1. **Clasificación**: HPO-Clas (15 trials, 14 h) no superó el baseline; `alpha=inv_freq` siempre empeora y `head_lr_mult=20` domina. `dat_tiny_512.yaml` queda como final.
2. **Calibración**: Dirichlet es el calibrador final (transfiere mejor que temperature bajo shift). Temperature ajustada en EyePACS **daña APTOS** en NLL (−23.7%); isotónica colapsa off-domain. El ECE solo no decide: en Messidor temperature gana ECE pero pierde NLL/Brier/sa-RPS.
3. **Segmentación**: el salto fue resolución (parches 256²), no HPO. Más datos ≠ mejor: A2 (683 coherentes) = **0.4734**; A6 (1613, todo mezclado) = 0.406; A8 (+retles) = 0.3919. `tjdr_uwf` suma +0.055 (SE 0.52→0.63); TJDR Topcon, eophtha, maples, diaretdb1, ddr_valid y retles restan o no aportan. TTA de flips (+0.008) es la única optimización que suma.
4. **Cuello de botella**: MA (microaneurisma de 3–8 px) es el límite real. O1 (sampling por clase), O2 (loss ponderada), O3 (B4) y O5 (copy-paste) fallaron; no es exposición, loss ni capacidad.
5. **Joint DAT**: backbone compartido 512+256 conserva QWK (0.8226) pero el FPN full-image da Dice 0.05. El sistema final son **dos modelos especializados**: DAT para clasificación + Deform-CAM, EfficientNet-B2 por parches para segmentación.
6. **Datos**: `Retinal-Lesions` se recibió por error creyendo que era FGADR; se integró como `retles` y se descartó por ablación. **FGADR real (1842) sigue pendiente de respuesta**. `Refined IDRiD` se descartó (train sin máscaras de lesión + crop incompatible).

## 4. Bugs ya cazados (no repetir)

1. Window divisibilidad: 512→8, 384→12, 256→8.
2. Leakage por paciente: `StratifiedGroupKFold`.
3. Messidor `.JPG` vs `.jpg` + labels google-brain.
4. Optimizer match `classifier` vs `cls_head`/`fpn`.
5. Captum `internal_batch_size=1`.
6. bf16 + backbone descongelado → loss 1200.
7. IDRiD `1. Microaneurysms` / `EX`/`SE` sufijos.
8. Albumentations mask → Tensor.
9. DDR `{name}.tif` vs IDRiD `{name}_MA.tif`.
10. Joint `rpe_table` dual-res → interpolación bicúbica.
11. `PatchDataset._len` borrado por un edit → smoke test no lo detectó; verificar `getitem` + DataLoader real.
12. `eval_segmenter.py` evaluaba el `test/` de cualquier dataset presente (mezclaba 479 imgs) → default = test fijo del CSV; `--datasets` para externa.
13. `train_segmenter.py` armaba pares recorriendo directorios → ahora el CSV es la fuente de verdad + filtro `data.datasets`.
14. `ddr_valid` con 0 lesiones: el split usa `segmentation label`, no `label`.
15. e-ophtha: 21 imágenes están en MA y EX a la vez → fusionar canales, no sobrescribir.
16. TJDR: colores de máscara sin mapa; resuelto con colormap de Labelme + código tercero + auditoría empírica (rojo→EX, verde→HE, amarillo→MA, azul→SE).
17. Confusión `retles` vs `fgadr`: carpeta y script renombrados; cada dataset vive en `data/<nombre-real>/`.
18. Reboots nocturnos mataron runners monolíticos → usar runs individuales reanudables.
19. Labels IDRiD: `prepare_idrid.py` concatenaba grading train/test y colisionaba IDs (42/81 labels mal). Fix: mapear cada split contra su CSV; distribución corregida `[11,4,25,19,22]`. Resultados X0/X1 previos superseded.

## 5. Qué falta (orden sugerido)

1. **Fase 4 — ONNX + eficiencia**: exportar `dat_tiny_512` y `seg_abl_A2` a ONNX, medir latencia CPU/GPU, FLOPs y escribir `docs/EFICIENCIA.md`.
2. **Fase 5 — Streamlit**: `app.py` con grado + Deform-CAM + máscara; mostrar juntas la regla Bayes k=10 y la derivación por entropía top-15%.
3. **Fase F — escritura**: sección de calibración/referral + figuras finales (reliability, risk-coverage, ablación).
4. **Opcional**: threshold tuning ordinal para QWK (no implementado; CPU, barato).
5. **FGADR real**: esperar respuesta de Zhou; si llega, entrar como fuente aislada con la misma regla de corte (≥0.4734).
6. **Investigación pendiente de la sesión anterior**: la última request de `dat-v2` ("cosas interesantes para agregar + bibliografía") falló por `APIError: reasoning encrypted_content has expired`; quedó sin responder.

**Cerrado en esta sesión**: X0, X0-bis, X1 (negativo), E0/E1 (baseline honesto + thresholds), X2/X3 (causal/consistencia), E2 HR-FPN 384/512, E3 MA two-stage (negativo) e IDRiD fine-tune (positivo como domain adaptation: QWK test 0.7567→0.8665, ECE cal 0.061; no reemplaza el modelo final). Segmentación final: **HR-FPN 512 + TTA + thresholds, test 0.5059** (MA 0.336 / HE 0.354 / EX 0.551 / SE 0.784); HR-FPN 384 0.4862; A2_val 0.4255; histórico test-selected 0.4814. Ensemble A2+HR-FPN val 0.523 pero test 0.4812: rechazado. Normalización de color Reinhard mejora IDRiD pero destruye DDR: no adoptada. E3 MA two-stage: candidatos 1e-7 recall 0.90, classifier AP 0.795 y refiner posD 0.530, pero val MA 0.500–0.512 < base 0.507; no se evaluó test. Ver `docs/IDRID_FINETUNE.md`, `docs/E3_MA_TWO_STAGE.md`, `docs/XAI_EVALUACION.md`, `docs/SEG_EXPERIMENTOS.md`.

## 6. Comandos de verificación rápida

```bash
mamba activate dat-ret

# Clasificación externa (aplica Dirichlet si el checkpoint lo trae)
python scripts/evaluate.py --checkpoint checkpoints/dat_tiny_512/best_calibrated_dirichlet.pt \
  --csv data/messidor/labels.csv --img-dir data/processed/messidor_512

# Calibración / referral (reproducible desde logits)
python scripts/dump_logits.py --checkpoint checkpoints/dat_tiny_512/best.pt
python scripts/eval_posteriors.py --out checkpoints/calibration
python scripts/referral_analysis.py --out checkpoints/calibration
python scripts/bootstrap_ci.py --out checkpoints/calibration

# Segmentación final (test fijo DDR 225 + IDRiD 27, con TTA)
python scripts/eval_segmenter.py --checkpoint checkpoints/seg_hrfpn_512/best.pt --split test --tta --patch-size 512 --stride 128

# Validación externa de segmentación (maples/diaretdb1/tjdr/tjdr_uwf)
python scripts/eval_segmenter.py --checkpoint checkpoints/seg_hrfpn_512/best.pt --split test \
  --patch-size 512 --stride 128 --datasets maples,diaretdb1,tjdr,tjdr_uwf --tta --out checkpoints/seg_hrfpn_512/eval_external_tta.json

# Reentrenar el segmentador final (~4-5 h)
python scripts/train_segmenter.py --config configs/segmenter_hrfpn_512.yaml

# Deform-CAM
python scripts/eval_xai.py --checkpoint checkpoints/dat_tiny_512/best.pt \
  --out checkpoints/dat_tiny_512/xai
```

## 7. Estado de git

`main` limpio al cierre X0-bis (40+ commits, ahead de `origin/main`). Único untracked: `dat-v1.json` y `dat-v2.json` (exports de conversación; decidir si se commitean o se agregan a `.gitignore`). Gitignored a propósito: `data/`, `checkpoints/`, `runs/`, `ppf/`, `entrega_tutor/`, `REPORTE_TRABAJO.md`, `PLAN_SEGMENTACION.md`, `hpo_*.db`.

## 8. Notas para el tutor

- Clasificación y explicabilidad cumplen los objetivos (QWK 0.82–0.90, AUC ref 0.95–0.98, Deform-CAM 2.2× Grad-CAM++). La calibración agrega el marco clínico: Dirichlet + umbral de Bayes k=10 + derivación por incertidumbre, con IC bootstrap y test ΔAUC.
- Segmentación: **0.48 mDice test** con 683 imágenes coherentes; el SOTA publicado en DDR ronda 0.52 y el objetivo original 0.65 excede lo publicado incluso con supervisión total. El cuello es MA; la ablación demuestra que el volumen sin coherencia de anotación degrada (A6/A8).
- El sistema final es de **dos modelos especializados**, no un único forward: DAT @512 para grado + Deform-CAM, EfficientNet-B2 @256 por parches + TTA para máscara. El joint dual-res queda como ablación negativa documentada.

> **Próxima sesión**: leer este archivo → `docs/REGISTRO_EXPERIMENTOS.md` → `docs/CALIBRACION.md` → `docs/ABLACION_DATOS.md`. Después elegir Fase 4, Fase 5 o la investigación pendiente.
