"""Ajusta umbrales por clase en validación (full-image sliding window).

Los umbrales se eligen solo en val; el test fijo se evalúa una vez con
`eval_segmenter.py --thresholds`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_segmenter import sliding_window_predict_scales  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402

NAMES = ['MA', 'HE', 'EX', 'SE']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--val-csv', default='data/splits/seg_fullres_val.csv')
    ap.add_argument('--datasets', default='ddr,idrid,tjdr_uwf')
    ap.add_argument('--patch-size', type=int, default=256)
    ap.add_argument('--stride', type=int, default=128)
    ap.add_argument('--tta', action='store_true')
    ap.add_argument('--tta-scales', default=None)
    ap.add_argument('--thresholds', default='0.05:0.96:0.05')
    ap.add_argument('--checkpoint2', default=None)
    ap.add_argument('--patch-size2', type=int, default=384)
    ap.add_argument('--stride2', type=int, default=128)
    ap.add_argument('--weights', default='0.5,0.5,0.5,0.5,0.5')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    ckpt_path = ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() \
        else Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    device = 'cuda'
    model = Segmenter(
        encoder=cfg['model']['encoder'],
        n_classes=cfg['model'].get('n_classes', 5),
        fpn_channels=cfg['model'].get('fpn_channels', 128),
        decoder=cfg['model'].get('decoder', 'fpn'),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    model2 = None
    if args.checkpoint2:
        ckpt2 = torch.load(args.checkpoint2, map_location='cpu',
                           weights_only=False)
        cfg2 = ckpt2['config']
        model2 = Segmenter(
            encoder=cfg2['model']['encoder'],
            n_classes=cfg2['model'].get('n_classes', 5),
            fpn_channels=cfg2['model'].get('fpn_channels', 128),
            decoder=cfg2['model'].get('decoder', 'fpn'),
        ).to(device)
        model2.load_state_dict(ckpt2['model'])
        model2.eval()
        print(f'ensemble con {args.checkpoint2}')

    start, stop, step = [float(x) for x in args.thresholds.split(':')]
    thresholds = np.arange(start, stop, step)
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    val = pd.read_csv(ROOT / args.val_csv)
    val = val[val['dataset'].isin(datasets)]

    # counts[c, t] = TP, FP, FN
    tp = np.zeros((5, len(thresholds)), dtype=np.float64)
    fp = np.zeros((5, len(thresholds)), dtype=np.float64)
    fn = np.zeros((5, len(thresholds)), dtype=np.float64)

    for _, r in tqdm(val.iterrows(), total=len(val), desc='tune thresholds'):
        ds, name = r['dataset'], r['image']
        img_path = ROOT / f'data/processed/seg_fullres/{ds}/train/images/{name}.jpg'
        mask_path = ROOT / f'data/processed/seg_fullres/{ds}/train/masks/{name}.npy'
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        scales = None
        if args.tta_scales:
            scales = [float(x) for x in args.tta_scales.split(',') if x.strip()]
        probs = sliding_window_predict_scales(model, img, args.patch_size,
                                              args.stride, device,
                                              tta=args.tta, scales=scales)
        if model2 is not None:
            probs2 = sliding_window_predict_scales(
                model2, img, args.patch_size2, args.stride2, device,
                tta=args.tta, scales=scales)
            if probs2.shape != probs.shape:
                probs2 = np.stack([
                    cv2.resize(probs2[c], (probs.shape[2], probs.shape[1]),
                               interpolation=cv2.INTER_LINEAR)
                    for c in range(probs2.shape[0])
                ])
            w = np.asarray([float(x) for x in args.weights.split(',')],
                           dtype=np.float32)[:, None, None]
            probs = w * probs + (1.0 - w) * probs2
            probs = probs / np.maximum(probs.sum(0, keepdims=True), 1e-8)
        gt = np.load(mask_path).astype(bool)  # (4,H,W)
        H, W = probs.shape[1], probs.shape[2]
        if gt.shape[1:] != (H, W):
            gt = np.stack([
                cv2.resize(gt[c].astype('uint8'), (W, H),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
                for c in range(4)
            ])
        for c in range(4):
            p = probs[c + 1].ravel()
            g = gt[c].ravel()
            for ti, t in enumerate(thresholds):
                pred = p >= t
                tp[c + 1, ti] += float((pred & g).sum())
                fp[c + 1, ti] += float((pred & ~g).sum())
                fn[c + 1, ti] += float((~pred & g).sum())

    dice = (2 * tp + 1e-8) / (2 * tp + fp + fn + 1e-8)
    best = {}
    curves = {}
    for c in range(1, 5):
        idx = int(np.argmax(dice[c]))
        best[NAMES[c - 1]] = float(thresholds[idx])
        curves[NAMES[c - 1]] = {
            'thresholds': thresholds.tolist(),
            'dice': dice[c].tolist(),
            'best_threshold': float(thresholds[idx]),
            'best_dice': float(dice[c, idx]),
        }
        print(f'{NAMES[c-1]}: best t={thresholds[idx]:.2f} dice={dice[c,idx]:.4f}')

    out = Path(args.out) if args.out else ckpt_path.parent / 'thresholds_val.json'
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        'checkpoint': str(ckpt_path.relative_to(ROOT)),
        'val_csv': args.val_csv,
        'datasets': datasets,
        'patch_size': args.patch_size,
        'stride': args.stride,
        'tta': args.tta,
        'tta_scales': args.tta_scales,
        'checkpoint2': args.checkpoint2,
        'weights': args.weights,
        'thresholds': best,
        'curves': curves,
    }, indent=2))
    print(f'guardado -> {out}')


if __name__ == '__main__':
    main()
