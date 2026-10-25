"""Entrenamiento del segmentador por parches 256².

Soporta dos encoders (ablacion):
  --encoder dat_tiny          : DAT-Tiny backbone (tesis)
  --encoder efficientnet_b2   : EfficientNet-B2 (fallback probado)

Loss: Focal + Dice 60/40 multiclass (5 clases: bg, MA, HE, EX, SE).
Inferencia sliding-window (eval_segmenter.py) reconstruye el mapa full-res.

Uso:
    python scripts/train_segmenter.py --config configs/segmenter_dat.yaml
    python scripts/train_segmenter.py --config configs/segmenter_efficientnet.yaml
"""
import argparse
import os
import sys

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.patch_dataset import PatchDataset
from src.models.losses import FocalDiceLoss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_patch_transforms(patch_size=256, train=True):
    if train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def dice_per_class(pred, gt, n_classes=5, smooth=1e-6):
    """pred, gt: [H,W] int64. Devuelve lista de Dice por clase + mDice."""
    dices = []
    for c in range(n_classes):
        p = (pred == c)
        g = (gt == c)
        inter = (p & g).sum()
        denom = p.sum() + g.sum()
        if c == 0 and g.sum() == 0 and p.sum() == 0:
            dices.append(1.0)
        elif g.sum() == 0 and p.sum() == 0:
            dices.append(1.0)
        elif g.sum() == 0 or p.sum() == 0:
            dices.append(0.0)
        else:
            dices.append(float(2 * inter / (denom + smooth)))
    return dices


@torch.no_grad()
def validate(model, val_pairs, patch_size, device, n_classes=5):
    model.eval()
    # val por parches fijos: 4 parches por imagen (cuadrantes) con semilla fija
    dices_all, ious_all = [], []
    for pair in val_pairs:
        img = cv2.imread(pair['img_path'])
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        masks = np.load(pair['mask_path'])  # (4, H, W)
        bg = (masks.sum(0) == 0).astype('uint8')
        gt = np.argmax(np.concatenate([bg[None], masks], 0), 0)

        # sliding window simple: 2x2 grid de 256 (centrado)
        H, W = img.shape[:2]
        coords = [(0, 0), (0, W - patch_size), (H - patch_size, 0),
                  (H - patch_size, W - patch_size)]
        # si la imagen es menor que patch_size en alguna dimension, ajustar
        pred_full = np.zeros((H, W), dtype='uint8')
        count = np.zeros((H, W), dtype='uint8')
        tf = get_patch_transforms(patch_size, train=False)
        for y0, x0 in coords:
            y0, x0 = max(y0, 0), max(x0, 0)
            patch = img[y0:y0 + patch_size, x0:x0 + patch_size]
            if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                patch = cv2.resize(patch, (patch_size, patch_size))
            out = tf(image=patch)
            x = out['image'].unsqueeze(0).to(device)
            logits = model(x)
            pred = logits.argmax(1)[0].cpu().numpy().astype('uint8')
            if patch.shape[0] != patch_size:
                pred = cv2.resize(pred, (W, H), interpolation=cv2.INTER_NEAREST)
            # acumular (promedio por voto mayoritario simplificado: ultimo gana en solape)
            pred_full[y0:y0 + patch_size, x0:x0 + patch_size] = pred
        dices = dice_per_class(pred_full, gt, n_classes)
        dices_all.append(dices)
    if not dices_all:
        return 0.0
    return float(np.mean([np.mean(d[1:]) if len(d) > 1 else d[0] for d in dices_all]))  # mDice sin fondo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    run_name = cfg.get('run_name', 'seg_patch')
    out_dir = os.path.join(ROOT, 'checkpoints', run_name)
    tb_dir = os.path.join(ROOT, 'runs', run_name)
    os.makedirs(out_dir, exist_ok=True)
    device = 'cuda'

    # --- datos full-res desde seg_fullres_train.csv (fuente de verdad) ---
    # Validacion: split desde train (seg_fullres_val.csv). NUNCA usar test para
    # early stopping; test se reserva para la evaluacion final.
    import pandas as pd
    train_pairs, val_pairs = [], []
    _train_csv = os.path.join(ROOT, 'data/splits/seg_fullres_train.csv')
    _val_csv = os.path.join(ROOT, cfg['data'].get(
        'val_csv', 'data/splits/seg_fullres_val.csv'))
    _want = cfg['data'].get('datasets', None)  # None = todas
    _val_keys = set()
    if os.path.exists(_val_csv):
        _vdf = pd.read_csv(_val_csv)
        if _want is not None:
            _vdf = _vdf[_vdf['dataset'].isin(_want)]
        _val_keys = set(zip(_vdf['dataset'], _vdf['image']))
        for _, r in _vdf.iterrows():
            ds, name = r['dataset'], r['image']
            ip = os.path.join(ROOT, f'data/processed/seg_fullres/{ds}/train/images/{name}.jpg')
            mp = os.path.join(ROOT, f'data/processed/seg_fullres/{ds}/train/masks/{name}.npy')
            if os.path.exists(ip) and os.path.exists(mp):
                val_pairs.append({'img_path': ip, 'mask_path': mp})
        print(f'val split: {len(val_pairs)} pares desde {_val_csv}')
    else:
        print(f'ADVERTENCIA: no existe {_val_csv}; se hara split 10% desde train')
    if os.path.exists(_train_csv):
        _df = pd.read_csv(_train_csv)
        if _want is not None:
            _df = _df[_df['dataset'].isin(_want)]
        for _, r in _df.iterrows():
            ds, name = r['dataset'], r['image']
            if (ds, name) in _val_keys:
                continue
            ip = os.path.join(ROOT, f'data/processed/seg_fullres/{ds}/train/images/{name}.jpg')
            mp = os.path.join(ROOT, f'data/processed/seg_fullres/{ds}/train/masks/{name}.npy')
            if os.path.exists(ip) and os.path.exists(mp):
                train_pairs.append({'img_path': ip, 'mask_path': mp})
    if _want is not None:
        print(f'filtro datasets: {_want} -> {len(train_pairs)} train / {len(val_pairs)} val')

    if not train_pairs:
        raise SystemExit('No hay pares train. Ejecutar scripts/prepare_seg_data.py.')

    if not val_pairs:
        import random
        random.seed(42)
        random.shuffle(train_pairs)
        n_val = max(1, len(train_pairs) // 10)
        val_pairs = train_pairs[:n_val]
        train_pairs = train_pairs[n_val:]

    print(f'train imagenes: {len(train_pairs)} | val imagenes: {len(val_pairs)}')

    patch_size = cfg['data'].get('patch_size', 256)
    patches_per_image = cfg['data'].get('patches_per_image', 12)
    class_weights = cfg['data'].get('class_weights', None)  # O1: two-stage por clase
    copypaste_prob = cfg['data'].get('copypaste_prob', 0.0)  # O5
    train_ds = PatchDataset(train_pairs, patch_size=patch_size,
                            patches_per_image=patches_per_image,
                            lesion_prob=0.70,
                            transform=get_patch_transforms(patch_size, train=True),
                            n_classes=cfg['model'].get('n_classes', 5),
                            class_weights=class_weights,
                            copypaste_prob=copypaste_prob)
    val_ds = PatchDataset(val_pairs, patch_size=patch_size,
                          patches_per_image=4,  # menos parches en val para estabilidad
                          lesion_prob=0.50,  # mas background en val
                          transform=get_patch_transforms(patch_size, train=False),
                          n_classes=cfg['model'].get('n_classes', 5))

    train_loader = DataLoader(train_ds, batch_size=cfg['train']['batch_size'],
                              shuffle=True, num_workers=cfg['data'].get('num_workers', 6),
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg['train']['batch_size'],
                            shuffle=False, num_workers=cfg['data'].get('num_workers', 6),
                            pin_memory=True)

    # --- modelo ---
    from src.models.segmenter import Segmenter
    model = Segmenter(
        encoder=cfg['model']['encoder'],
        n_classes=cfg['model'].get('n_classes', 5),
        fpn_channels=cfg['model'].get('fpn_channels', 128),
        dat_pretrained=cfg['model'].get('dat_pretrained'),
        decoder=cfg['model'].get('decoder', 'fpn'),
    ).to(device)
    init_from = cfg['model'].get('init_from')
    if init_from:
        ip = os.path.join(ROOT, init_from)
        if os.path.exists(ip):
            ck = torch.load(ip, map_location='cpu', weights_only=False)
            sd = ck.get('model', ck)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            print(f'init_from {init_from}: {len(missing)} missing, '
                  f'{len(unexpected)} unexpected')
        else:
            print(f'ADVERTENCIA: init_from no existe: {ip}')
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'modelo: {cfg["model"]["encoder"]} ({n_params:.1f}M params)')

    criterion = FocalDiceLoss(n_classes=cfg['model'].get('n_classes', 5),
                              dice_weight=cfg['train'].get('dice_weight', 0.6),
                              focal_weight=cfg['train'].get('focal_weight', 0.4),
                              focal_alpha=cfg['train'].get('focal_alpha', None),
                              dice_weights=cfg['train'].get('dice_weights', None))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['train']['lr'],
                                  weight_decay=cfg['train'].get('weight_decay', 1e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg['train']['epochs'])

    writer = SummaryWriter(tb_dir)
    best = 0.0
    patience = cfg['train'].get('early_stop_patience', 8)
    bad = 0

    for epoch in range(cfg['train']['epochs']):
        model.train()
        losses = []
        for imgs, masks in tqdm(train_loader, desc=f'epoch {epoch + 1}/{cfg["train"]["epochs"]}', dynamic_ncols=True):
            imgs, masks = imgs.to(device), masks.to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['train'].get('amp', True)):
                logits = model(imgs)
                loss = criterion(logits, masks)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()

        vdice = validate(model, val_pairs, patch_size, device,
                         n_classes=cfg['model'].get('n_classes', 5))
        print(f'epoch {epoch + 1}/{cfg["train"]["epochs"]} | '
              f'loss {np.mean(losses):.4f} | val mDice {vdice:.4f}')
        writer.add_scalar('train/loss', np.mean(losses), epoch)
        writer.add_scalar('val/mDice', vdice, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        if vdice > best:
            best = vdice
            torch.save({'model': model.state_dict(), 'config': cfg,
                        'epoch': epoch, 'dice': vdice},
                       os.path.join(out_dir, 'best.pt'))
            print(f'  -> mejor Dice {vdice:.4f}')
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f'early stopping ({patience} sin mejora)')
                break
    writer.close()
    print(f'fin. mejor val mDice: {best:.4f} -> {out_dir}/best.pt')


if __name__ == '__main__':
    main()
