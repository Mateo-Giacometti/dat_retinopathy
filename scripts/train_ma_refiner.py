"""E3.2 — refiner binario MA sobre parches de candidatos."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.losses import FocalDiceLoss  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_tf(train):
    if train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


class PatchMaskDataset(Dataset):
    def __init__(self, csv_path, split, train=False):
        df = pd.read_csv(csv_path)
        self.df = df[df['split'] == split].reset_index(drop=True)
        self.root = Path(csv_path).parent
        self.tf = get_tf(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.imread(str(self.root / r['patch']))
        if img is None:
            raise RuntimeError(r['patch'])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        m = cv2.imread(str(self.root / r['mask']), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise RuntimeError(r['mask'])
        out = self.tf(image=img, mask=m)
        return out['image'], (out['mask'] > 127).float()


@torch.no_grad()
def evaluate(model, loader, device, crit):
    model.eval()
    tp = fp = fn = 0
    pos_inter = pos_den = 0.0
    empty_fp = empty_n = 0.0
    loss_sum = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=device == 'cuda'):
            logits = model(x)
            loss = crit(logits.float(), y)
        p = torch.sigmoid(logits.float())[:, 0]
        pred = p >= 0.5
        yb = y > 0.5
        tp += int((pred & yb).sum())
        fp += int((pred & ~yb).sum())
        fn += int((~pred & yb).sum())
        for j in range(len(y)):
            inter = float((pred[j] & yb[j]).sum())
            den = float(pred[j].sum() + yb[j].sum())
            if yb[j].any():
                pos_inter += 2 * inter
                pos_den += den
            else:
                empty_fp += float(pred[j].sum())
                empty_n += 1
        loss_sum += float(loss) * len(y)
        n += len(y)
    micro = 2 * tp / (2 * tp + fp + fn + 1e-8)
    pos_dice = pos_inter / (pos_den + 1e-8)
    return {'loss': loss_sum / max(n, 1), 'micro_dice': float(micro),
            'pos_dice': float(pos_dice),
            'empty_fp_px': float(empty_fp / max(empty_n, 1)), 'n': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-csv',
                    default='checkpoints/ma_stage2/candidates/train/candidates_masks.csv')
    ap.add_argument('--val-csv',
                    default='checkpoints/ma_stage2/candidates/val/candidates_masks.csv')
    ap.add_argument('--out-dir', default='checkpoints/ma_stage2')
    ap.add_argument('--encoder', default='efficientnet_b0')
    ap.add_argument('--fpn-channels', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--patience', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    seed_all(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    train_ds = PatchMaskDataset(args.train_csv, 'train', True)
    val_ds = PatchMaskDataset(args.val_csv, 'val', False)
    print(f'train parches {len(train_ds)} | val {len(val_ds)}')
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers,
                            pin_memory=True)
    model = Segmenter(encoder=args.encoder, n_classes=1,
                      fpn_channels=args.fpn_channels,
                      decoder='fpn').to(args.device)
    crit = FocalDiceLoss(n_classes=1, dice_weight=0.7,
                         focal_weight=0.3, gamma=2.0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_ep, bad = -1.0, -1, 0
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        run, n = 0.0, 0
        for x, y in tqdm(train_loader, desc=f'refiner {ep}/{args.epochs}'):
            x, y = x.to(args.device), y.to(args.device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16,
                                enabled=args.device == 'cuda'):
                logits = model(x)
                loss = crit(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += float(loss) * len(y)
            n += len(y)
        sched.step()
        vm = evaluate(model, val_loader, args.device, crit)
        rec = {'epoch': ep, 'train_loss': run / max(n, 1), **vm}
        hist.append(rec)
        print(f"ep {ep}: train={rec['train_loss']:.4f} val={vm['loss']:.4f} "
              f"microD={vm['micro_dice']:.4f} posD={vm['pos_dice']:.4f} "
              f"emptyFP={vm['empty_fp_px']:.1f}")
        score = vm['pos_dice'] - 0.2 * vm['empty_fp_px'] / 16384.0
        if score > best:
            best, best_ep, bad = score, ep, 0
            torch.save({'model': model.state_dict(), 'args': vars(args),
                        'metrics': vm, 'epoch': ep},
                       os.path.join(args.out_dir, 'ma_refiner_best.pt'))
        else:
            bad += 1
            if bad >= args.patience:
                print('early stop')
                break
    (Path(args.out_dir) / 'ma_refiner_history.json').write_text(
        json.dumps({'history': hist, 'best_epoch': best_ep}, indent=2))
    print(f'mejor epoch {best_ep} -> {args.out_dir}/ma_refiner_best.pt')


if __name__ == '__main__':
    main()
