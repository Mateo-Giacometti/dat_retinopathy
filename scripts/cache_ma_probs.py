"""Cachea el mapa de probabilidad MA del segmentador base (E3)."""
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
    sub = 'train' if split in ('train', 'val') else 'test'
    out = []
    for _, r in df.iterrows():
        ds, name = r['dataset'], r['image']
        img = ROOT / f'data/processed/seg_fullres/{ds}/{sub}/images/{name}.jpg'
        mask = ROOT / f'data/processed/seg_fullres/{ds}/{sub}/masks/{name}.npy'
        if img.exists() and mask.exists():
            out.append({'dataset': ds, 'name': name, 'img': img, 'mask': mask})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/seg_hrfpn_512/best.pt')
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    ap.add_argument('--datasets', default='ddr,idrid,tjdr_uwf')
    ap.add_argument('--patch-size', type=int, default=512)
    ap.add_argument('--stride', type=int, default=128)
    ap.add_argument('--tta', action='store_true')
    ap.add_argument('--out-dir', default='checkpoints/ma_stage2/cache')
    ap.add_argument('--max-images', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    model, _ = load_model(ROOT / args.checkpoint, args.device)
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    recs = records(args.split, datasets)
    if args.max_images:
        recs = recs[:args.max_images]
    out_dir = ROOT / args.out_dir / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for rec in tqdm(recs, desc=f'cache MA {args.split}'):
        key = f"{rec['dataset']}__{rec['name']}"
        dst = out_dir / f'{key}.npz'
        if dst.exists():
            manifest.append({'key': key, **{k: str(rec[k]) for k in ('dataset', 'name')}})
            continue
        img = cv2.imread(str(rec['img']))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        probs = sliding_window_predict_scales(
            model, img, args.patch_size, args.stride, args.device,
            tta=args.tta, scales=None)
        H, W = probs.shape[1], probs.shape[2]
        gt = np.load(rec['mask'])[0]
        if gt.shape != (H, W):
            gt = cv2.resize(gt.astype('uint8'), (W, H),
                            interpolation=cv2.INTER_NEAREST)
        np.savez_compressed(dst, ma=probs[1].astype('float16'),
                            gt=(gt > 0).astype('uint8'))
        manifest.append({'key': key, 'dataset': rec['dataset'],
                         'name': rec['name'], 'shape': [H, W],
                         'tta': bool(args.tta)})
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'{len(manifest)} mapas -> {out_dir}')


if __name__ == '__main__':
    main()
