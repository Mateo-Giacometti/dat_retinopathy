"""Crea un split de validación desde el train de segmentación.

Evita el leakage de usar `seg_fullres_test.csv` para early stopping.
Estratifica por dataset y usa 15% (mínimo 1 imagen por dataset).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-csv', default='data/splits/seg_fullres_train.csv')
    ap.add_argument('--out', default='data/splits/seg_fullres_val.csv')
    ap.add_argument('--frac', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--link-root', default='data/processed/seg_fullres',
                    help='crea {link_root}/{ds}/val/ con symlinks a train')
    args = ap.parse_args()

    df = pd.read_csv(ROOT / args.train_csv)
    required = {'image', 'dataset'}
    if not required.issubset(df.columns):
        raise ValueError(f'{args.train_csv} debe tener columnas {required}')

    rng = np.random.default_rng(args.seed)
    vals = []
    for ds, group in df.groupby('dataset', sort=True):
        n = len(group)
        n_val = max(1, int(round(args.frac * n)))
        n_val = min(n_val, n - 1) if n > 1 else 1
        idx = rng.choice(n, size=n_val, replace=False)
        vals.append(group.iloc[idx][['image', 'dataset']])
    val = pd.concat(vals, ignore_index=True)
    val = val.sort_values(['dataset', 'image']).reset_index(drop=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    val.to_csv(out, index=False)
    print(f'val: {len(val)} imágenes -> {out}')
    print(val.groupby('dataset').size().to_string())

    train_keys = set(zip(df['dataset'], df['image']))
    val_keys = set(zip(val['dataset'], val['image']))
    if train_keys & val_keys != val_keys:
        raise RuntimeError('el val no es subconjunto del train')
    print(f'train: {len(df)} | val: {len(val)} | train sin val: {len(df) - len(val)}')

    link_root = ROOT / args.link_root
    linked = 0
    for _, r in val.iterrows():
        ds, name = r['dataset'], r['image']
        for kind, ext in (('images', '.jpg'), ('masks', '.npy')):
            src = link_root / ds / 'train' / kind / f'{name}{ext}'
            dst = link_root / ds / 'val' / kind / f'{name}{ext}'
            if not src.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(src.resolve())
                linked += 1
    print(f'symlinks val: {linked}')


if __name__ == '__main__':
    main()
