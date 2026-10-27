"""Fine-tune del clasificador DAT-Tiny en IDRiD grading (dominio adaptación).

Estrategias: lp (linear probe), part (última etapa + head), full.
La selección se hace por QWK medio de 5-fold CV sobre train; test se evalúa
una sola vez con el ensemble de folds de la estrategia elegida.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import DRDataset  # noqa: E402
from src.data.transforms import get_train_transforms, get_val_transforms  # noqa: E402
from src.engine import train_one_epoch  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.models import build_model  # noqa: E402
from src.models.losses import FocalLoss  # noqa: E402

IMG_DIR = ROOT / 'data/processed/idrid_cls_512/train'
TEST_DIR = ROOT / 'data/processed/idrid_cls_512/test'
SPLITS = ROOT / 'data/splits/idrid_cls_folds'
BASE_CKPT = ROOT / 'checkpoints/dat_tiny_512/best.pt'
OUT = ROOT / 'checkpoints/idrid_ft'


def load_base(device):
    ck = torch.load(BASE_CKPT, map_location='cpu', weights_only=False)
    cfg = ck['config']
    cfg['model']['img_size'] = 512
    cfg['model']['pretrained'] = None
    model = build_model(cfg['model']).to(device)
    model.load_state_dict(ck['model'])
    return model, cfg


def set_trainable(model, strategy):
    for n, p in model.named_parameters():
        if strategy == 'full':
            p.requires_grad = True
        elif strategy == 'lp':
            p.requires_grad = ('cls_head' in n or 'cls_norm' in n)
        elif strategy == 'part':
            p.requires_grad = (n.startswith('backbone.stages.3') or
                               n.startswith('backbone.down_projs.2') or
                               'cls_head' in n or 'cls_norm' in n)
        else:
            raise ValueError(strategy)


def optimizer_for(model, strategy, lr_backbone, lr_head, weight_decay):
    head, backbone = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if 'cls_head' in n or 'cls_norm' in n:
            head.append(p)
        else:
            backbone.append(p)
    groups = [{'params': head, 'lr': lr_head}]
    if backbone:
        groups.append({'params': backbone, 'lr': lr_backbone})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def scheduler_for(opt, epochs, steps_per_epoch, accum, warmup_epochs):
    total = max(1, math.ceil(steps_per_epoch / accum)) * epochs
    warm = max(1, math.ceil(steps_per_epoch / accum)) * warmup_epochs

    def fn(step):
        if step < warm:
            return step / warm
        progress = (step - warm) / max(1, total - warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits_all, y_all = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True):
            logits = model(x)
        logits_all.append(logits.float().cpu())
        y_all.append(y)
    return torch.cat(logits_all).numpy(), torch.cat(y_all).numpy()


def metrics_from_logits(logits, y):
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    m = compute_metrics(y, probs, num_classes=5)
    return m


def fit_temperature(logits, y):
    x = torch.from_numpy(logits).float()
    yy = torch.from_numpy(y).long()
    logt = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x / torch.exp(logt), yy)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.exp(logt).item())


def make_loaders(train_csv, val_csv, bs, workers):
    train_ds = DRDataset(str(train_csv), str(IMG_DIR),
                         transform=get_train_transforms(512))
    val_ds = DRDataset(str(val_csv), str(IMG_DIR),
                       transform=get_val_transforms(512))
    tr = DataLoader(train_ds, batch_size=bs, shuffle=True,
                    num_workers=workers, pin_memory=True, drop_last=True,
                    persistent_workers=True, prefetch_factor=4)
    va = DataLoader(val_ds, batch_size=bs * 2, shuffle=False,
                    num_workers=workers, pin_memory=True,
                    persistent_workers=True)
    return tr, va, len(train_ds), len(val_ds)


def train_fold(strategy, fold, args, device):
    model, _ = load_base(device)
    set_trainable(model, strategy)
    n_trainable = sum(p.numel() for p in model.parameters()
                      if p.requires_grad) / 1e6
    train_csv = SPLITS / f'fold{fold}_train.csv'
    val_csv = SPLITS / f'fold{fold}_val.csv'
    tr, va, ntr, nva = make_loaders(train_csv, val_csv, args.batch_size,
                                    args.workers)
    out_dir = OUT / strategy
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f'fold{fold}.pt'
    if args.resume and ckpt_path.exists():
        print(f'[{strategy} f{fold}] ya existe, salto')
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        logits_oof = np.load(out_dir / f'fold{fold}_oof.npz')
        return ck['metrics'], logits_oof['logits'], logits_oof['y']

    criterion = FocalLoss(gamma=args.gamma, alpha=None)
    opt = optimizer_for(model, strategy, args.lr_backbone, args.lr_head,
                        args.weight_decay)
    sched = scheduler_for(opt, args.epochs, len(tr), args.grad_accum,
                          args.warmup_epochs)
    print(f'[{strategy} f{fold}] trainable={n_trainable:.1f}M '
          f'train={ntr} val={nva}')

    best_qwk, best_ep, bad = -1.0, -1, 0
    history = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(
            model, tr, opt, criterion, device, scheduler=sched,
            accum_steps=args.grad_accum, amp=True, epoch=ep - 1,
            num_epochs=args.epochs, logger=None)
        logits, y = predict(model, va, device)
        m = metrics_from_logits(logits, y)
        rec = {'epoch': ep, 'loss': loss, 'qwk': m['qwk'],
               'acc': m['accuracy'], 'auc_macro': m['auc_macro'],
               'auc_ref': m['auc_referable'], 'sec': time.time() - t0}
        history.append(rec)
        print(f"[{strategy} f{fold}] ep {ep}: loss={loss:.4f} "
              f"QWK={m['qwk']:.4f} AUC={m['auc_macro']:.4f} "
              f"acc={m['accuracy']:.4f} ({rec['sec']:.1f}s)")
        if m['qwk'] > best_qwk:
            best_qwk, best_ep, bad = m['qwk'], ep, 0
            torch.save({'model': model.state_dict(), 'strategy': strategy,
                        'fold': fold, 'epoch': ep, 'metrics': m,
                        'args': vars(args)}, ckpt_path)
            np.savez(out_dir / f'fold{fold}_oof.npz', logits=logits, y=y)
        else:
            bad += 1
            if bad >= args.patience:
                print(f'[{strategy} f{fold}] early stop')
                break
    (out_dir / f'fold{fold}_history.json').write_text(json.dumps(history, indent=2))
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    z = np.load(out_dir / f'fold{fold}_oof.npz')
    return ck['metrics'], z['logits'], z['y']


def cv(strategy, args, device):
    folds = []
    oof_logits, oof_y = [], []
    for k in range(5):
        m, logits, y = train_fold(strategy, k, args, device)
        folds.append(m)
        oof_logits.append(logits)
        oof_y.append(y)
    logits = np.concatenate(oof_logits)
    y = np.concatenate(oof_y)
    temp = fit_temperature(logits, y)
    summary = {
        'strategy': strategy,
        'n_trainable': None,
        'folds': [{k: v for k, v in f.items()
                   if k in ('qwk', 'accuracy', 'auc_macro', 'auc_referable',
                            'ece', 'brier')} for f in folds],
        'mean_qwk': float(np.mean([f['qwk'] for f in folds])),
        'std_qwk': float(np.std([f['qwk'] for f in folds])),
        'mean_auc': float(np.mean([f['auc_macro'] for f in folds])),
        'mean_auc_ref': float(np.mean([f['auc_referable'] for f in folds])),
        'temperature_oof': temp,
    }
    summary['oof'] = metrics_from_logits(logits, y)
    summary['oof_calibrated'] = metrics_from_logits(logits / temp, y)
    (OUT / f'cv_{strategy}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in (
        'strategy', 'mean_qwk', 'std_qwk', 'mean_auc', 'mean_auc_ref',
        'temperature_oof')}, indent=2))
    return summary


@torch.no_grad()
def test_ensemble(strategy, temperature, args, device):
    test_csv = ROOT / 'data/splits/idrid_cls_test.csv'
    ds = DRDataset(str(test_csv), str(TEST_DIR),
                   transform=get_val_transforms(512))
    loader = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
    sums, n = None, 0
    for k in range(5):
        ck = torch.load(OUT / strategy / f'fold{k}.pt', map_location='cpu',
                        weights_only=False)
        model, _ = load_base(device)
        model.load_state_dict(ck['model'])
        model.eval()
        logits, y = predict(model, loader, device)
        sums = logits if sums is None else sums + logits
        n += 1
    logits = sums / n
    y = y  # same order
    np.savez(OUT / f'test_{strategy}_logits.npz', logits=logits, y=y)
    raw = metrics_from_logits(logits, y)
    cal = metrics_from_logits(logits / temperature, y)
    report = {'strategy': strategy, 'n_images': int(len(y)),
              'temperature': float(temperature),
              'raw': raw, 'calibrated': cal}
    (OUT / f'test_{strategy}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({
        'strategy': strategy,
        'raw_qwk': raw['qwk'], 'calibrated_qwk': cal['qwk'],
        'raw_acc': raw['accuracy'], 'calibrated_acc': cal['accuracy'],
        'raw_auc': raw['auc_macro'], 'calibrated_auc': cal['auc_macro'],
        'raw_ece': raw['ece'], 'calibrated_ece': cal['ece'],
    }, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['cv', 'test'], required=True)
    ap.add_argument('--strategy', choices=['lp', 'part', 'full'], required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=8)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--lr-backbone', type=float, default=3e-5)
    ap.add_argument('--lr-head', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--warmup-epochs', type=int, default=1)
    ap.add_argument('--gamma', type=float, default=2.0)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--temperature', type=float, default=None)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    if args.mode == 'cv':
        cv(args.strategy, args, args.device)
    else:
        temp = args.temperature
        if temp is None:
            cvj = json.load(open(OUT / f'cv_{args.strategy}.json'))
            temp = cvj['temperature_oof']
        test_ensemble(args.strategy, temp, args, args.device)


if __name__ == '__main__':
    main()
