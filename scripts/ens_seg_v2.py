"""Promedia las probabilidades de varios segmentadores y guarda val_hist.npz por combinacion.

En una sola pasada por imagen predice con cada corrida (con su propia escala y TTA de
espejos) y arma todas las combinaciones pedidas. El resultado se compara con
compare_seeds_seg_v2.py. Solo validacion.

Uso: python scripts/ens_seg_v2.py --comb NOMBRE=RUN+RUN [NOMBRE=RUN+RUN+RUN ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.seg_v2 import load_items, read_image, read_mask  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402
from src.seg_metrics import image_hist, predict  # noqa: E402


def load_model(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    c = ck['config']['model']
    m = Segmenter(encoder=c['encoder'], decoder=c['decoder'], n_classes=5, fpn_channels=c['fpn_channels'],
                  dat_img_size=c.get('dat_img_size', 256))
    m.load_state_dict(ck['model'])
    return m.cuda().eval(), ck['config']['data'].get('fov_size')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--comb', nargs='+', required=True)
    ap.add_argument('--csv', default='configs/splits/seg_v2_val.csv')
    ap.add_argument('--peso', default='best.pt')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    comb = {k: v.split('+') for k, v in (c.split('=') for c in a.comb)}
    runs = sorted({r for v in comb.values() for r in v})
    M = {r: load_model(ROOT / 'checkpoints' / r / a.peso) for r in runs}
    items = load_items(a.csv)[:a.limit]
    H = {k: [] for k in comb}
    for i, it in enumerate(items):
        img, g = read_image(it), torch.from_numpy(read_mask(it)).cuda()
        P = {r: predict(m, img, patch=512, stride=256, tta=True, size=s) for r, (m, s) in M.items()}
        for k, v in comb.items():
            H[k].append(image_hist(sum(P[r] for r in v) / len(v), g).cpu().numpy())
        del P
        if (i + 1) % 10 == 0:
            print(f'{i + 1}/{len(items)}', flush=True)
    names = np.array([f"{i['dataset']}/{i['image']}" for i in items])
    target = np.array([i['dataset'] in ('ddr', 'idrid') for i in items])
    for k, v in comb.items():
        o = ROOT / 'checkpoints' / k
        o.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(o / 'val_hist.npz', H=np.stack(H[k]).astype('int32'), names=names, target=target)
        (o / 'combinacion.json').write_text(json.dumps({'corridas': v, 'peso': a.peso, 'csv': a.csv}))
    print('listo', list(comb))


if __name__ == '__main__':
    main()
