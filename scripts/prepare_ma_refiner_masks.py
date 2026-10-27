"""Genera máscaras MA para los parches de candidatos (E3.2)."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]


def crop_with_pad(arr, cx, cy, size):
    h, w = arr.shape[:2]
    half = size // 2
    x0, y0 = cx - half, cy - half
    x1, y1 = x0 + size, y0 + size
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x1 - w), max(0, y1 - h)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    crop = arr[y0:y1, x0:x1]
    if pl or pt or pr or pb:
        crop = cv2.copyMakeBorder(crop, pt, pb, pl, pr,
                                  cv2.BORDER_REFLECT_101)
    return crop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='train', choices=['train', 'val'])
    ap.add_argument('--size', type=int, default=128)
    args = ap.parse_args()
    base = ROOT / 'checkpoints/ma_stage2/candidates' / args.split
    df = pd.read_csv(base / 'candidates.csv')
    out_dir = base / 'masks'
    out_dir.mkdir(exist_ok=True)
    paths = []
    for (ds, name), grp in tqdm(df.groupby(['dataset', 'image']),
                                desc=f'masks {args.split}'):
        mask = np.load(ROOT / f'data/processed/seg_fullres/{ds}/train/masks/{name}.npy')[0] > 0
        for _, r in grp.iterrows():
            crop = crop_with_pad(mask.astype('uint8'), int(r['cx']),
                                 int(r['cy']), args.size)
            stem = Path(r['patch']).stem
            rel = f'masks/{stem}.png'
            cv2.imwrite(str(base / rel), crop * 255)
            paths.append(rel)
    df['mask'] = paths
    out = base / 'candidates_masks.csv'
    df.to_csv(out, index=False)
    print(df.shape, '->', out)
    print('positivos', int(df['label'].sum()),
          'con máscara', int((df['mask'].map(
              lambda p: (base / p).exists())).sum()))


if __name__ == '__main__':
    main()
