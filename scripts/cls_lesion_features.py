"""Resumen por foto de las lesiones detectadas por el segmentador v2 (brazo K2).

Por cada foto original: cantidad de regiones, area y probabilidad maxima de MA, HE,
EX y SE, con los umbrales de eval_val.json. Guarda cada 100 fotos y es reanudable.

Uso: python scripts/cls_lesion_features.py --csv data/splits/eyepacs_val.csv \
         --img-dir data/eyepacs/train --ext .jpeg --run seg_v2_r1_s42 \
         --out checkpoints/cls_fusion/lesiones_eyepacs_val.csv
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.seg_v2 import LESIONS, crop_fov  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402
from src.seg_metrics import predict  # noqa: E402


def load(path):
    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    x0, y0, x1, y1 = crop_fov(im)
    im = im[y0:y1, x0:x1].copy()
    return im, int((cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) > 10).sum())


def main():
    ap = argparse.ArgumentParser()
    for k in ('--csv', '--img-dir', '--run', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--ext', default='.jpeg')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    run = ROOT / 'checkpoints' / a.run
    ev = json.load(open(run / 'eval_val.json'))
    th = torch.tensor([ev['umbrales'][k] for k in LESIONS]).cuda()
    ck = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
    c = ck['config']['model']
    model = Segmenter(encoder=c['encoder'], decoder=c['decoder'], n_classes=5,
                      fpn_channels=c['fpn_channels'])
    model.load_state_dict(ck['model'])
    model.cuda().eval()
    names = pd.read_csv(a.csv).image.astype(str).tolist()
    names = names[:a.limit] if a.limit else names
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(out).to_dict('records') if out.exists() else []
    done = {str(r['image']) for r in rows}
    todo = [n for n in names if n not in done]
    print(f'{a.run} umbrales {ev["umbrales"]} | hechas {len(done)} | faltan {len(todo)}', flush=True)
    t0 = time.time()
    path = lambda n: Path(a.img_dir) / (n + a.ext)  # noqa: E731
    with ThreadPoolExecutor(4) as ex:
        q = [ex.submit(load, path(n)) for n in todo[:6]]
        for i, n in enumerate(todo):
            im, retina = q.pop(0).result()
            if i + 6 < len(todo):
                q.append(ex.submit(load, path(todo[i + 6])))
            p = predict(model, im, patch=ev['patch'], stride=ev['stride'], tta=False,
                        size=ev.get('size'))[1:]
            m = (p >= th[:, None, None]).byte().cpu().numpy()
            mx = p.amax((1, 2)).tolist()
            r = {'image': n, 'lado': max(im.shape[:2]), 'retina_px': retina}
            for k, name in enumerate(LESIONS):
                r |= {f'{name}_n': cv2.connectedComponents(m[k], connectivity=8)[0] - 1,
                      f'{name}_px': int(m[k].sum()), f'{name}_pmax': mx[k]}
            rows.append(r)
            if (i + 1) % 100 == 0 or i + 1 == len(todo):
                tmp = out.with_suffix('.tmp')
                pd.DataFrame(rows).to_csv(tmp, index=False)
                tmp.replace(out)
                print(f'{i + 1}/{len(todo)} | {(time.time() - t0) / (i + 1):.2f} s/foto', flush=True)


if __name__ == '__main__':
    main()
