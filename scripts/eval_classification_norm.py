"""Evalúa normalización de color para clasificación cross-dataset.

Métodos: none, reinhard (LAB a estadísticas de EyePACS), hist (mapeo de
cuantiles por canal a EyePACS). Reporta QWK/AUC/ECE por dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.transforms import get_val_transforms  # noqa: E402
from src.engine import evaluate  # noqa: E402
from src.models import build_model  # noqa: E402


def load_reference(n=500, seed=42):
    df = pd.read_csv(ROOT / 'data/splits/eyepacs_train.csv')
    df = df.sample(n=min(n, len(df)), random_state=seed)
    labs, chans = [], []
    for _, r in df.iterrows():
        p = ROOT / 'data/processed/eyepacs_512' / f"{r['image']}.jpg"
        img = cv2.imread(str(p))
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        lab = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        labs.append(lab.reshape(-1, 3))
        chans.append(rgb.reshape(-1, 3))
    lab = np.concatenate(labs, axis=0)
    rgb = np.concatenate(chans, axis=0)
    qs = np.linspace(0, 100, 256)
    return {
        'lab_mean': lab.mean(0).tolist(),
        'lab_std': (lab.std(0) + 1e-6).tolist(),
        'rgb_quantiles': np.percentile(rgb, qs, axis=0).tolist(),
        'quantile_grid': qs.tolist(),
    }


def apply_norm(img_rgb, method, ref):
    if method == 'none':
        return img_rgb
    if method == 'reinhard':
        lab = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        mean = np.array(ref['lab_mean'], dtype=np.float32)
        std = np.array(ref['lab_std'], dtype=np.float32)
        cur_mean = lab.reshape(-1, 3).mean(0)
        cur_std = lab.reshape(-1, 3).std(0) + 1e-6
        out = (lab - cur_mean) / cur_std * std + mean
        out = np.clip(out, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)
    if method == 'hist':
        src = img_rgb.astype(np.float32)
        ref_q = np.array(ref['rgb_quantiles'], dtype=np.float32)
        grid = np.array(ref['quantile_grid'], dtype=np.float32)
        out = np.empty_like(src)
        for c in range(3):
            src_q = np.percentile(src[..., c], grid)
            out[..., c] = np.interp(src[..., c], src_q, ref_q[:, c])
        return np.clip(out, 0, 255).astype(np.uint8)
    raise ValueError(method)


class NormDataset(Dataset):
    def __init__(self, df, img_dir, method, ref, transform):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.method = method
        self.ref = ref
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        name = re.sub(r'(?i)\.(jpe?g|png)$', '', str(r['image']))
        img = cv2.imread(str(self.img_dir / f'{name}.jpg'))
        if img is None:
            raise FileNotFoundError(self.img_dir / f'{name}.jpg')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = apply_norm(img, self.method, self.ref)
        x = self.transform(image=img)['image']
        return x, int(r['level'])


def dataset_frames(name):
    if name == 'idrid':
        df = pd.read_csv(ROOT / 'data/splits/idrid_seg.csv').dropna(subset=['level'])
        return df[['image', 'level']], ROOT / 'data/processed/idrid_512'
    if name == 'ddr':
        df = pd.read_csv(ROOT / 'data/splits/seg_fullres_test.csv')
        df = df[df['dataset'] == 'ddr'].copy()
        g = pd.read_csv(ROOT / 'data/ddr/DR_grading.csv')
        g['name'] = g['id_code'].astype(str).str.replace(r'\.jpg$', '', regex=True)
        lv = dict(zip(g['name'], g['diagnosis']))
        df['level'] = df['image'].map(lv)
        df = df.dropna(subset=['level'])
        return df[['image', 'level']], ROOT / 'data/processed/ddr_seg_512'
    if name == 'aptos':
        df = pd.read_csv(ROOT / 'data/aptos/train.csv')
        df = df.rename(columns={'id_code': 'image', 'diagnosis': 'level'})
        return df[['image', 'level']], ROOT / 'data/processed/aptos_512'
    if name == 'messidor':
        df = pd.read_csv(ROOT / 'data/messidor/labels.csv')
        return df[['image', 'level']], ROOT / 'data/processed/messidor_512'
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/dat_tiny_512/best.pt')
    ap.add_argument('--out', default='checkpoints/dat_tiny_512/color_norm_report.json')
    ap.add_argument('--datasets', default='idrid,ddr,aptos,messidor')
    ap.add_argument('--methods', default='none,reinhard,hist')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    ckpt = torch.load(ROOT / args.checkpoint, map_location='cpu',
                      weights_only=False)
    cfg = ckpt['config']
    cfg['model']['img_size'] = 512
    model = build_model({**cfg['model'], 'pretrained': None})
    model.load_state_dict(ckpt['model'])
    model.to(args.device).eval()
    ref = load_reference()
    transform = get_val_transforms(512)

    report = {'checkpoint': args.checkpoint, 'methods': {}, 'datasets': {}}
    for method in args.methods.split(','):
        method = method.strip()
        report['methods'][method] = {}
        for ds in args.datasets.split(','):
            ds = ds.strip()
            df, img_dir = dataset_frames(ds)
            loader = DataLoader(
                NormDataset(df, img_dir, method, ref, transform),
                batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True)
            m = evaluate(model, loader, args.device, desc=f'{method}/{ds}')
            keep = {k: m[k] for k in ('qwk', 'accuracy', 'auc_macro',
                                      'auc_referable', 'ece', 'brier')}
            report['methods'][method][ds] = keep
            report['datasets'].setdefault(ds, {})[method] = keep
            print(f"{method:9s} {ds:9s} n={len(df):5d} "
                  f"QWK={keep['qwk']:.4f} AUC={keep['auc_macro']:.4f} "
                  f"ECE={keep['ece']:.4f}")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f'reporte -> {out}')


if __name__ == '__main__':
    main()
