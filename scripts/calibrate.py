"""Ajuste post-hoc de calibracion (temperature / Platt) y re-evaluacion.

Uso:
    python scripts/calibrate.py --checkpoint checkpoints/dat_tiny_512/best.pt \
        --csv data/splits/eyepacs_val.csv --img-dir data/processed/eyepacs_512 \
        --method temp   # o platt
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import DRDataset
from src.data.transforms import get_val_transforms
from src.metrics import compute_metrics
from src.xai.calibration import TemperatureScaling, fit_temperature

import torch.nn.functional as F


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        imgs = batch[0].to(device)
        labels = batch[1]
        logits = model(imgs)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--method', choices=['temp', 'platt'], default='temp')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    img_size = cfg['data']['img_size']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if 'multitask' in cfg:
        from src.models.multitask import DATMultiTask
        model = DATMultiTask(cls_checkpoint=cfg['multitask']['cls_checkpoint'])
        model.load_state_dict(ckpt['model'])
        model = model.classifier.to(device)
    else:
        cfg['model']['img_size'] = img_size
        from src.models import build_model
        model = build_model({**cfg['model'], 'pretrained': None})
        model.load_state_dict(ckpt['model'])
        model = model.to(device)

    import pandas as pd
    df = pd.read_csv(args.csv)
    # normalizar columnas
    if 'diagnosis' in df.columns:
        df = df.rename(columns={'id_code': 'image', 'diagnosis': 'level'})
    elif 'image' not in df.columns:
        df = df.rename(columns={df.columns[0]: 'image', df.columns[1]: 'level'})

    ds = DRDataset.__new__(DRDataset)
    ds.df, ds.img_dir, ds.img_ext = df, args.img_dir, '.jpg'
    ds.mask_dir, ds.mask_ext = None, '.png'
    ds.transform = get_val_transforms(img_size)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=8, pin_memory=True)

    logits, y_true = collect_logits(model, loader, device)
    y_prob = torch.softmax(torch.from_numpy(logits), 1).numpy()
    before = compute_metrics(y_true, y_prob)
    print(f'Antes: ECE {before["ece"]:.4f}  Brier {before["brier"]:.4f}  QWK {before["qwk"]:.4f}')

    if args.method == 'temp':
        T = fit_temperature(logits, y_true)
        y_prob_cal = torch.softmax(torch.from_numpy(logits) / T, 1).numpy()
        after = compute_metrics(y_true, y_prob_cal)
        print(f'T* = {T:.4f}  ->  ECE {after["ece"]:.4f}  Brier {after["brier"]:.4f}  QWK {after["qwk"]:.4f}')
        out = {'temperature': T, 'before': {k: before[k] for k in ('ece', 'brier', 'qwk')},
               'after': {k: after[k] for k in ('ece', 'brier', 'qwk')}}
        # guardar checkpoint calibrado
        ckpt['temperature'] = T
        ckpt['calibration'] = out
    else:
        # Platt: logistic regression por clase (one-vs-rest) sobre logits
        from sklearn.linear_model import LogisticRegression
        # entrenar Platt sobre val logits (multinomial)
        clf = LogisticRegression(multi_class='multinomial', max_iter=500)
        clf.fit(logits, y_true)
        y_prob_cal = clf.predict_proba(logits)
        after = compute_metrics(y_true, y_prob_cal)
        print(f'Platt -> ECE {after["ece"]:.4f}  Brier {after["brier"]:.4f}  QWK {after["qwk"]:.4f}')
        out = {'platt_coef': clf.coef_.tolist(), 'before': {k: before[k] for k in ('ece', 'brier', 'qwk')},
               'after': {k: after[k] for k in ('ece', 'brier', 'qwk')}}

    out_dir = args.out or os.path.dirname(args.checkpoint)
    os.makedirs(out_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.csv))[0]
    with open(os.path.join(out_dir, f'calibration_{args.method}_{tag}.json'), 'w') as f:
        json.dump(out, f, indent=2)
    # guardar checkpoint calibrado solo para temp
    if args.method == 'temp':
        torch.save(ckpt, os.path.join(out_dir, 'best_calibrated.pt'))
        print(f'guardado {out_dir}/best_calibrated.pt + calibration_{args.method}_{tag}.json')


if __name__ == '__main__':
    main()
