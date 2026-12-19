# PLAN DETALLADO — DAT para clasificación + segmentación (joint con máscaras reales)

## Objetivo
Probar si un **único backbone DAT compartido**, entrenado a la vez en EyePACS (clasificación, 35k) y en `seg_fullres` (segmentación, 437), supera los dos modelos separados. Es el "DAT para ambas tareas" que faltaba.

## Por qué el transfer no alcanzó (Fase 1)
`seg_dat_clasinit` (backbone init desde `dat_tiny_512/best.pt`, QWK 0.824) dio **mDice 0.379** vs **0.377** con ImageNet — empate. La inicialización fundus-específica no aporta para segmentación de parches. El cuello no es el pretrain, es la falta de entrenamiento conjunto.

> **Corrección (2026-12-18).** Esta conclusión no vale. `seg_dat_clasinit` no arrancó desde el
> clasificador: arrancó con pesos al azar. El checkpoint `dat_tiny_512/best.pt` guarda los pesos
> con el prefijo `backbone.`, y `DATExtractor` los cargaba con `strict=False` sin quitarlo, así que
> no cargó ninguno y no dio error. Comprobado sobre el checkpoint guardado
> (`seg_dat_clasinit/best.pt`): la similitud coseno del primer filtro (`patch_proj.0`) es 0.011 con
> el clasificador y 0.009 con ImageNet. En `seg_dat_patch`, que sí cargó ImageNet, da 0.998.
> Por lo tanto, 0.379 contra 0.377 compara pesos al azar contra ImageNet y no dice nada sobre
> arrancar desde el clasificador. Tampoco sostiene que "el cuello no es el pretrain". El cargador
> se corrigió (`load_dat_weights` en `src/models/segmenter.py`, que falla si carga menos del 85%
> de los pesos), y el experimento se repite en la v2 como SD (ver `docs/BITACORA_SEG_V2.md`,
> secciones "Error encontrado en la v1" y "SD"). El texto original queda arriba sin cambios para
> que se pueda auditar.

## Diseño del joint (Fase 2)

### Modelo
`DATMultiTask` ya existe (`src/models/multitask.py:9`): `classifier` (DAT + head 5) + `FPNHead` (4 stages → 5 clases). `forward(x, return_seg=True)` → `(logits [B,5], seg [B,5,512,512])` si `x` es 512². Para parches 256² la FPN ya es 256² nativo.

### Problema técnico a resolver antes de entrenar (Fase 2a)
El DAT se inicializó con `img_size=512` → `rpe_table` de stage 3 es `63×63` (para `Hk=32`). Si en el mismo entrenamiento se le pasa un parche 256², stage 3 ve `H=16` → espera `31×31`. Sin parche, `grid_sample` falla por shape mismatch.

**Fix** (`src/models/vendor/dat/dat_blocks.py:280`): interpolar `rpe_table` on-the-fly al tamaño real `H,W`:
```python
if rpe_table.shape[1] != 2*H-1 or rpe_table.shape[2] != 2*W-1:
    rpe_table = F.interpolate(rpe_table.unsqueeze(0), size=(2*H-1, 2*W-1), mode='bicubic').squeeze(0)
```
Costo despreciable, idéntico a `load_pretrained`.

### Datos
- **Clasificación**: `DRDataset` sobre `data/splits/eyepacs_train.csv` (31.612) + `eyepacs_val.csv` (3.514), `get_train_transforms(512)` / `get_val_transforms(512)`, sin máscara.
- **Segmentación**: `PatchDataset` sobre `seg_fullres` (437 train → 393/44 split 90/10), `patch_size=256, patches_per_image=12, lesion_prob=0.70`, `FocalDiceLoss(n_classes=5, 0.6/0.4)`.
- Ambos loaders viven en el mismo loop; cada iteración consume un batch de cada uno.

### Entrenamiento (`scripts/train_joint.py` + `configs/joint_real.yaml`)
```yaml
run_name: joint_real
data: {cls_train_csv, cls_val_csv, seg_root: seg_fullres, patch_size: 256}
model: {cls_checkpoint: checkpoints/dat_tiny_512/best.pt}
train: {epochs: 20, batch_size: 4, lr: 2.0e-4, lr_backbone: 1.0e-5, seg_weight: 1.0, amp: true}
```
Loss: `Focal(logits, label) + 1.0 * FocalDice(seg_256, mask_256)` (seg en 256, no en 512 — evita el doble forward a dos resoluciones).
Optimizador: 2 grupos (backbone 1e-5, heads 2e-4), `clip_grad_norm 1.0`, `CosineAnnealingLR`.

### Loop (`scripts/train_joint.py`)
```
seg_iter = iter(seg_train_loader)
for cls_batch in cls_train_loader:
    imgs_c, labels_c = cls_batch
    try: imgs_s, masks_s = next(seg_iter) except: seg_iter = iter(...)

    with autocast(bfloat16):
        logits_c, _       = model(imgs_c, return_seg=True)  # ignora seg_c (512, sin GT)
        _,       seg_p    = model(imgs_s, return_seg=True)  # seg en 256
        loss = Focal(logits_c) + seg_weight * FocalDice(seg_p, masks_s)
    loss.backward(); clip; step
```
Valida ambos: QWK (cls_val, 512 full) + mDice (seg_val, 4 parches fijos por imagen, `validate()`).

### Criterio de éxito
- Si `mDice > 0.40` y `QWK > 0.80` → el joint supera a los separados (0.13 y 0.43) manteniendo clasificación.
- Si no, se documenta como ablación negativa y se mantiene el par de modelos separados como producto.

## Ejecución
1. Fase 2a: parchear `dat_blocks.py` (rpe interpolation) — 5 min.
2. Fase 2b: `python scripts/train_joint.py --config configs/joint_real.yaml` — ~6 h (20 épocas × ~18 min, 2 forwards por iter).
3. Fase 3: `eval_segmenter.py` sobre el joint vs `seg_efficientnet_patch` (ya 0.43) y `eval_xai` para Deform-CAM.
