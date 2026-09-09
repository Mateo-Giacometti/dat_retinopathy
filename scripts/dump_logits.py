"""Vuelca logits crudos + labels del clasificador para analisis de calibracion.

Guarda data/logits/{eyepacs_val,aptos,messidor2}.npz con arrays
'logits' [N,5] float32 y 'labels' [N] int64. Los logits son SIN calibrar
(checkpoint best.pt, no best_calibrated.pt): la calibracion se ajusta
despues sobre estos archivos, sin GPU.

Uso:
    python scripts/dump_logits.py --checkpoint checkpoints/dat_tiny_512/best.pt
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import DRDataset
from src.data.transforms import get_val_transforms

SETS = {
    'eyepacs_val': ('data/splits/eyepacs_val.csv', 'data/processed/eyepacs_512',
                    {'image': 'image', 'level': 'level'}),
    'aptos': ('data/aptos/train.csv', 'data/processed/aptos_512',
              {'image': 'id_code', 'level': 'diagnosis'}),
    'messidor2': ('data/messidor/labels.csv', 'data/processed/messidor_512',
                  {'image': 'image', 'level': 'level'}),
}


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []
    for imgs, labels in loader:
        logits = model(imgs.to(device))
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(np.asarray(labels))
    return np.concatenate(all_logits), np.concatenate(all_labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/dat_tiny_512/best.pt')
    ap.add_argument('--out-dir', default='data/logits')
    ap.add_argument('--batch-size', type=int, default=32)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    img_size = cfg['data']['img_size']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    from src.models import build_model
    model = build_model({**cfg['model'], 'pretrained': None})
    model.load_state_dict(ckpt['model'])
    model = model.to(device).eval()

    os.makedirs(args.out_dir, exist_ok=True)
    for name, (csv, img_dir, cols) in SETS.items():
        df = pd.read_csv(csv)[[cols['image'], cols['level']]]
        df = df.rename(columns={cols['image']: 'image', cols['level']: 'level'})
        tmp = f'/tmp/opencode/{name}.csv'
        df.to_csv(tmp, index=False)
        ds = DRDataset(tmp, img_dir, transform=get_val_transforms(img_size))
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=8, pin_memory=True)
        logits, labels = collect(model, loader, device)
        out = os.path.join(args.out_dir, f'{name}.npz')
        np.savez_compressed(out, logits=logits.astype(np.float32),
                            labels=labels.astype(np.int64))
        print(f'{name}: N={len(labels)} -> {out}')


if __name__ == '__main__':
    main()
