"""Logits del clasificador por foto y por espejo (original, horizontal, vertical, ambos).

Uso: python scripts/cls_logits_tta.py --checkpoint checkpoints/dat_tiny_512/best.pt \
         --lista data/splits/eyepacs_val.csv --img-dir data/processed/eyepacs_512 --out x.npz
"""
import argparse
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.transforms import get_val_transforms  # noqa: E402
from src.models import build_model  # noqa: E402

FLIPS = ([], [3], [2], [2, 3])


class Fotos(Dataset):
    def __init__(self, names, d, size):
        self.n, self.d, self.t = names, d, get_val_transforms(size)

    def __len__(self):
        return len(self.n)

    def __getitem__(self, i):
        p = os.path.join(self.d, re.sub(r'(?i)\.(jpe?g|png)$', '', self.n[i]) + '.jpg')
        im = cv2.imread(p)
        if im is None:
            raise FileNotFoundError(p)
        return self.t(image=cv2.cvtColor(im, cv2.COLOR_BGR2RGB))['image']


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    for k in ('--checkpoint', '--lista', '--img-dir', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--sin-tta', action='store_true')
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    cfg = ck['config']
    size = cfg['data']['img_size']
    m = build_model({**cfg['model'], 'img_size': size, 'pretrained': None})
    m.load_state_dict(ck['model'])
    m.cuda().eval()
    names = pd.read_csv(a.lista).image.astype(str).tolist()
    out = []
    for x in DataLoader(Fotos(names, a.img_dir, size), batch_size=a.bs, num_workers=6):
        x = x.cuda()
        out.append(torch.stack([m(torch.flip(x, f) if f else x).float()
                                for f in (FLIPS[:1] if a.sin_tta else FLIPS)], 1).cpu().numpy())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, logits=np.concatenate(out), image=np.array(names))
    print(a.out, np.concatenate(out).shape)


if __name__ == '__main__':
    main()
