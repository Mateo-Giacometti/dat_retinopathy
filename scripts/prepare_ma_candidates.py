"""Genera parches de candidatos MA para la etapa 2 (E3.1)."""
from __future__ import annotations

import argparse
import json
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
from ma_candidates import load_model  # noqa: E402


def records(split, datasets):
    csv = ROOT / f'data/splits/seg_fullres_{split}.csv'
    df = pd.read_csv(csv)
    df = df[df['dataset'].isin(datasets)]
    if split == 'train':
        v = pd.read_csv(ROOT / 'data/splits/seg_fullres_val.csv')
        vkeys = set(zip(v['dataset'], v['image']))
        mask = [(d, n) not in vkeys
                for d, n in zip(df['dataset'], df['image'])]
        df = df[mask]
    sub = 'train' if split in ('train', 'val') else 'test'
    out = []
    for _, r in df.iterrows():
        ds, name = r['dataset'], r['image']
        img = ROOT / f'data/processed/seg_fullres/{ds}/{sub}/images/{name}.jpg'
        mask = ROOT / f'data/processed/seg_fullres/{ds}/{sub}/masks/{name}.npy'
        if img.exists() and mask.exists():
            out.append({'dataset': ds, 'name': name, 'img': img, 'mask': mask})
    return out


def crop_with_pad(img, cx, cy, size):
    h, w = img.shape[:2]
    half = size // 2
    x0, y0 = cx - half, cy - half
    x1, y1 = x0 + size, y0 + size
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x1 - w), max(0, y1 - h)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    crop = img[y0:y1, x0:x1]
    if pl or pt or pr or pb:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr,
                                  cv2.BORDER_REFLECT_101)
    return crop


def window_any(mask, cx, cy, size):
    h, w = mask.shape[:2]
    half = size // 2
    x0, y0 = max(0, cx - half), max(0, cy - half)
    x1, y1 = min(w, cx + half), min(h, cy + half)
    return bool(mask[y0:y1, x0:x1].any())


def candidate_rows(ma, gt, thr, patch_size, max_neg, rng):
    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        (ma >= thr).astype('uint8'), connectivity=8)
    rows = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        x, y, w, h = [int(v) for v in stats[i, :4]]
        comp = labels[y:y + h, x:x + w] == i
        ys, xs = np.where(comp)
        k = int(np.argmax(ma[y:y + h, x:x + w][ys, xs]))
        cy, cx = y + int(ys[k]), x + int(xs[k])
        rows.append({'label': int(window_any(gt, cx, cy, patch_size)),
                     'area': area, 'cx': cx, 'cy': cy,
                     'score': float(ma[cy, cx])})
    pos = [r for r in rows if r['label'] == 1]
    neg = [r for r in rows if r['label'] == 0]
    if max_neg and len(neg) > max_neg:
        idx = rng.choice(len(neg), max_neg, replace=False)
        neg = [neg[j] for j in idx]
    return pos + neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/seg_hrfpn_512/best.pt')
    ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--datasets', default='ddr,idrid,tjdr_uwf')
    ap.add_argument('--threshold', type=float, default=1e-6)
    ap.add_argument('--patch-size', type=int, default=128)
    ap.add_argument('--max-neg-per-image', type=int, default=200)
    ap.add_argument('--cache-dir', default='checkpoints/ma_stage2/cache')
    ap.add_argument('--out-dir', default='checkpoints/ma_stage2/candidates')
    ap.add_argument('--max-images', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    recs = records(args.split, datasets)
    if args.max_images:
        recs = recs[:args.max_images]
    out_dir = ROOT / args.out_dir / args.split
    patch_dir = out_dir / 'patches'
    patch_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / args.cache_dir / args.split
    model = None
    if args.split == 'train':
        model, _ = load_model(ROOT / args.checkpoint, args.device)
    rng = np.random.default_rng(args.seed)
    rows = []
    stats = {'candidates': 0, 'positive': 0, 'negative': 0,
             'components': 0, 'covered': 0}
    for rec in tqdm(recs, desc=f'MA candidates {args.split}'):
        key = f"{rec['dataset']}__{rec['name']}"
        cache = cache_dir / f'{key}.npz'
        gt = np.load(rec['mask'])[0] > 0
        img = cv2.imread(str(rec['img']))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if cache.exists():
            z = np.load(cache)
            ma = z['ma'].astype('float32')
        else:
            probs = sliding_window_predict_scales(
                model, img, 512, 128, args.device, tta=False, scales=None)
            ma = probs[1]
        H, W = ma.shape
        if gt.shape != (H, W):
            gt = cv2.resize(gt.astype('uint8'), (W, H),
                            interpolation=cv2.INTER_NEAREST) > 0
        cand = candidate_rows(ma, gt, args.threshold, args.patch_size,
                              args.max_neg_per_image, rng)
        stats['candidates'] += len(cand)
        for j, c in enumerate(cand):
            crop = crop_with_pad(img, c['cx'], c['cy'], args.patch_size)
            name = f'{key}__{j:04d}.jpg'
            cv2.imwrite(str(patch_dir / name),
                        cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({
                'dataset': rec['dataset'], 'image': rec['name'],
                'split': args.split, 'patch': f'patches/{name}',
                'label': c['label'], 'area': c['area'],
                'cx': c['cx'], 'cy': c['cy'], 'score': c['score'],
            })
            stats['positive' if c['label'] else 'negative'] += 1
        ncomp, _, _, _ = cv2.connectedComponentsWithStats(
            gt.astype('uint8'), connectivity=8)
        stats['components'] += max(0, int(ncomp) - 1)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'candidates.csv', index=False)
    summary = {**stats, 'images': len(recs),
               'threshold': args.threshold, 'patch_size': args.patch_size}
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'-> {out_dir}')


if __name__ == '__main__':
    main()
