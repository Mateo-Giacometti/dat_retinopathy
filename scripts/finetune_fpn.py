"""Contingencia Fase 3 (propuesta SS5.2): fine-tune de la rama de segmentacion
con las mascaras reales de DDR (lesion_segmentation/train, 383 imagenes).

Variantes:
  - default: backbone CONGELADO, solo FPN (rapido, aisla la rama)
  - --unfreeze: backbone con LR bajo (1e-5) + FPN a 3e-4, con BCE+Dice
    (mejora la calibracion/cobertura que el Dice puro satura)

Split interno DDR train -> 300/83 para early stopping por Dice; evaluacion
final sobre DDR test (225) e IDRiD (81) como conjuntos no vistos.

Uso:
    python scripts/finetune_fpn.py
    python scripts/finetune_fpn.py --unfreeze --out checkpoints/fpn_ddr_unfreeze
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import DRDataset
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.losses import DiceLoss
from src.models.multitask import DATMultiTask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(ROOT, 'data/processed/ddr_seg_512')
MASK_DIR = os.path.join(ROOT, 'data/processed/ddr_masks_512', 'ALL')
MT_CKPT = os.path.join(ROOT, 'checkpoints/dat_tiny_multitask/best.pt')
GRAD_TXT = os.path.join(ROOT, 'data/ddr/full/DDR_dataset/DDR-dataset/DR_grading/train.txt')

SEED = 42


def build_csv():
    names = sorted(f[:-4] for f in os.listdir(IMG_DIR) if f.endswith('.jpg'))
    labels = {}
    with open(GRAD_TXT) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                labels[parts[0][:-4]] = int(parts[1])
    df = pd.DataFrame({'image': names,
                       'level': [labels.get(n, 0) for n in names]})
    df.to_csv(os.path.join(ROOT, 'data/splits/ddr_seg_train.csv'), index=False)
    return df


@torch.no_grad()
def dice_val(model, loader, device):
    model.eval()
    dices = []
    for batch in tqdm(loader, desc='[val dice]', dynamic_ncols=True):
        imgs = batch[0].to(device, non_blocking=True)
        masks = batch[2]
        _, seg = model(imgs, return_seg=True)
        p = (torch.sigmoid(seg.float())[:, 0] > 0.5)
        for i in range(len(masks)):
            gt = masks[i] > 0
            if not gt.any():
                continue
            inter = (p[i].cpu() & gt).sum().item()
            denom = p[i].cpu().sum().item() + gt.sum().item()
            dices.append(2 * inter / (denom + 1e-8))
    return float(np.mean(dices)) if dices else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unfreeze', action='store_true',
                    help='descongelar backbone (LR bajo) + BCE+Dice')
    ap.add_argument('--out', default='checkpoints/fpn_ddr_finetune')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr-fpn', type=float, default=3e-4)
    ap.add_argument('--lr-backbone', type=float, default=1e-5)
    ap.add_argument('--recall-weight', type=float, default=0.0,
                    help='penaliza 1-recall (soft) sobre sigmoid: fuerza cobertura')
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = 'cuda'

    df = build_csv()
    train_df = df.sample(300, random_state=SEED)
    val_df = df.drop(train_df.index).reset_index(drop=True)
    train_df = train_df.reset_index(drop=True)
    train_df.to_csv(os.path.join(ROOT, 'data/splits/ddr_seg_train_sub.csv'), index=False)
    val_df.to_csv(os.path.join(ROOT, 'data/splits/ddr_seg_val_sub.csv'), index=False)
    print(f'DDR train: {len(train_df)} | val: {len(val_df)} | unfreeze: {args.unfreeze}')

    mt = torch.load(MT_CKPT, map_location='cpu', weights_only=False)
    model = DATMultiTask(cls_checkpoint=mt['config']['multitask']['cls_checkpoint'])
    model.load_state_dict(mt['model'])
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith('fpn') or args.unfreeze
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f'parametros entrenables: {n_train:.2f}M')

    train_ds = DRDataset(os.path.join(ROOT, 'data/splits/ddr_seg_train_sub.csv'),
                         IMG_DIR, transform=get_train_transforms(512),
                         mask_dir=MASK_DIR)
    val_ds = DRDataset(os.path.join(ROOT, 'data/splits/ddr_seg_val_sub.csv'),
                       IMG_DIR, transform=get_val_transforms(512),
                       mask_dir=MASK_DIR)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=6, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=6, pin_memory=True)

    if args.unfreeze:
        groups = [
            {'params': [p for n, p in model.named_parameters()
                        if p.requires_grad and not n.startswith('fpn')],
             'lr': args.lr_backbone},
            {'params': [p for n, p in model.named_parameters()
                        if p.requires_grad and n.startswith('fpn')],
             'lr': args.lr_fpn},
        ]
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr_fpn, weight_decay=1e-4)

    dice_crit = DiceLoss()
    bce_crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(20.0).to(device))
    os.makedirs(args.out, exist_ok=True)

    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f'epoch {epoch + 1}/{args.epochs}',
                          dynamic_ncols=True):
            imgs = batch[0].to(device, non_blocking=True)
            masks = batch[2].to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _, seg = model(imgs, return_seg=True)
                loss = dice_crit(seg, masks)
                if args.unfreeze:
                    loss = loss + 0.5 * bce_crit(seg.float()[:, 0], masks)
                if args.recall_weight > 0:
                    p = torch.sigmoid(seg.float()[:, 0])
                    recall = (p * masks).sum(1) / (masks.sum(1) + 1e-8)
                    loss = loss + args.recall_weight * (1.0 - recall).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        vdice = dice_val(model, val_loader, device)
        print(f'epoch {epoch + 1}/{args.epochs} | loss {np.mean(losses):.4f} | '
              f'val Dice {vdice:.4f}')
        if vdice > best:
            best = vdice
            torch.save({'model': model.state_dict(),
                        'config': {'multitask': {
                            'cls_checkpoint': mt['config']['multitask']['cls_checkpoint']},
                                   'data': {'img_size': 512}},
                        'epoch': epoch, 'dice': vdice},
                       os.path.join(args.out, 'best.pt'))
            print(f'  -> mejor Dice {vdice:.4f} guardado')

    print(f'\nfin. mejor val Dice: {best:.4f} -> {args.out}/best.pt')


if __name__ == '__main__':
    main()
