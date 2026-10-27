"""E3.1 — clasificador binario de candidatos MA."""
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
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def transforms(train, size):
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


class CandidateDataset(Dataset):
    def __init__(self, csv_path, split, size=128, train=False):
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df['split'] == split].reset_index(drop=True)
        self.root = Path(csv_path).parent
        self.size = size
        self.tf = transforms(train, size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        path = self.root / r['patch']
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f'no se pudo leer {path}')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.tf(image=img)['image']
        return img, torch.tensor(float(r['label']), dtype=torch.float32)


def evaluate(model, loader, device, crit):
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16,
                                enabled=device == 'cuda'):
                logits = model(x).squeeze(1)
                loss = crit(logits.float(), y)
            loss_sum += float(loss) * len(y)
            n += len(y)
            ps.append(torch.sigmoid(logits.float()).cpu().numpy())
            ys.append(y.cpu().numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    ap = average_precision_score(y, p) if y.min() != y.max() else 0.0
    auc = roc_auc_score(y, p) if y.min() != y.max() else 0.0
    best = {'f1': 0.0, 'thr': 0.5, 'precision': 0.0, 'recall': 0.0}
    for thr in np.linspace(0.05, 0.95, 91):
        pred = p >= thr
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int(((~pred) & (y == 1)).sum())
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        if f1 > best['f1']:
            best = {'f1': float(f1), 'thr': float(thr),
                    'precision': float(prec), 'recall': float(rec)}
    return {'loss': loss_sum / max(n, 1), 'ap': float(ap), 'auc': float(auc),
            **best, 'n': int(n), 'pos': int(y.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-csv',
                    default='checkpoints/ma_stage2/candidates/train/candidates.csv')
    ap.add_argument('--val-csv',
                    default='checkpoints/ma_stage2/candidates/val/candidates.csv')
    ap.add_argument('--out-dir', default='checkpoints/ma_stage2')
    ap.add_argument('--model', default='efficientnet_b0')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--size', type=int, default=128)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    seed_all(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    train_ds = CandidateDataset(args.train_csv, 'train', args.size, True)
    val_ds = CandidateDataset(args.val_csv, 'val', args.size, False)
    print(f'train candidatos: {len(train_ds)} | val: {len(val_ds)}')
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit('CSV de candidatos vacío')
    pos = float(train_ds.df['label'].sum())
    neg = len(train_ds) - pos
    pos_weight = min(neg / max(pos, 1.0), 10.0)
    print(f'pos={int(pos)} neg={int(neg)} pos_weight={pos_weight:.2f}')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    import timm
    model = timm.create_model(args.model, pretrained=True, num_classes=1).to(args.device)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight],
                                                        device=args.device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_ap, best_epoch, bad = -1.0, -1, 0
    hist = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in tqdm(train_loader, desc=f'epoch {epoch}/{args.epochs}'):
            x, y = x.to(args.device), y.to(args.device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16,
                                enabled=args.device == 'cuda'):
                logits = model(x).squeeze(1)
                loss = crit(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(y)
            n += len(y)
        sched.step()
        vm = evaluate(model, val_loader, args.device, crit)
        rec = {'epoch': epoch, 'train_loss': total / max(n, 1), **vm}
        hist.append(rec)
        print(f"ep {epoch}: train={rec['train_loss']:.4f} "
              f"val_loss={vm['loss']:.4f} AP={vm['ap']:.4f} "
              f"F1={vm['f1']:.4f}@{vm['thr']:.2f} AUC={vm['auc']:.4f}")
        if vm['ap'] > best_ap:
            best_ap, best_epoch, bad = vm['ap'], epoch, 0
            torch.save({'model': model.state_dict(), 'args': vars(args),
                        'metrics': vm, 'epoch': epoch, 'pos_weight': pos_weight},
                       os.path.join(args.out_dir, 'ma_classifier_best.pt'))
        else:
            bad += 1
            if bad >= args.patience:
                print('early stop')
                break
    (Path(args.out_dir) / 'ma_classifier_history.json').write_text(
        json.dumps({'history': hist, 'best_epoch': best_epoch,
                    'best_ap': best_ap}, indent=2))
    print(f'mejor epoch {best_epoch} AP {best_ap:.4f} -> '
          f'{Path(args.out_dir) / "ma_classifier_best.pt"}')


if __name__ == '__main__':
    main()
