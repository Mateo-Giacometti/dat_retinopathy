"""Deteccion por lesion a igual cantidad de falsos positivos (curva FROC), en val.

Los umbrales que maximizan el Dice dejan a cada modelo en un punto distinto de
sensibilidad y falsas alarmas. Aca se compara la sensibilidad con los mismos
falsos positivos por imagen. Una lesion cuenta como detectada si la prediccion
la toca (igual que eval_seg_v2.py).

Uso: python scripts/froc_seg_v2.py --runs seg_v2_r1_s42 seg_v2_l1_s42 --out docs/registro/x.json
     (el primero es la referencia)
     Con --b, compara el promedio de semillas de --b contra el de --runs.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.seg_v2 import LESIONS, load_items, read_image, read_mask  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402
from src.seg_metrics import bin_of, bootstrap, predict  # noqa: E402

BINS = np.arange(4, 1024, 12)  # umbrales en logit, de -16 a 16 (todo el rango)
FPS = (1, 2, 4, 8)              # falsos positivos por imagen, fijados de antemano


def count_one(b, m):
    """b: bins predichos, m: mascara. -> n lesiones, detectadas[T], fp[T]."""
    ng, lg = cv2.connectedComponents(m, connectivity=8)
    top = np.zeros(ng, 'int64')
    np.maximum.at(top, lg[m > 0], b[m > 0])
    det = (top[1:, None] >= BINS).sum(0)
    fp = []
    for t in BINS:
        q = (b >= t).astype('uint8')
        n, l = cv2.connectedComponents(q, connectivity=8)
        fp.append(n - 1 - len(np.unique(l[(q & m) > 0])))
    return ng - 1, det, np.array(fp)


def run_counts(run, items):
    f = ROOT / 'checkpoints' / run / 'val_froc.npz'
    names = np.array([f"{i['dataset']}/{i['image']}" for i in items])
    if f.exists():
        z = np.load(f)
        assert (z['names'] == names).all() and (z['bins'] == BINS).all()
        return z['n'], z['det'], z['fp']
    pj = json.load(open(ROOT / 'checkpoints' / run / 'eval_val.json'))
    ck = torch.load(ROOT / pj['checkpoint'], map_location='cpu', weights_only=False)
    c = ck['config']['model']
    model = Segmenter(encoder=c['encoder'], decoder=c['decoder'], n_classes=5,
                      fpn_channels=c['fpn_channels'], dat_img_size=c.get('dat_img_size', 256))
    model.load_state_dict(ck['model'])
    model.cuda().eval()
    kw = {k: pj.get(k) for k in ('patch', 'stride', 'tta', 'size')}
    n, det, fp = [], [], []
    with ThreadPoolExecutor(4) as ex:
        for it in items:
            b = bin_of(predict(model, read_image(it), **kw)[1:]).cpu().numpy().astype('int32')
            g = read_mask(it)
            r = list(ex.map(lambda c: count_one(b[c], (g >> c) & 1), range(4)))
            n.append([x[0] for x in r]); det.append([x[1] for x in r]); fp.append([x[2] for x in r])
    n, det, fp = map(np.array, (n, det, fp))
    np.savez_compressed(f, n=n, det=det, fp=fp, names=names, bins=BINS)
    return n, det, fp


def sens_at(n, det, fp):
    """Sensibilidad [4 lesiones + media, len(FPS)], bajando el umbral desde el mas alto."""
    s = det.sum(0) / np.maximum(n.sum(0), 1)[:, None]
    x = np.maximum.accumulate(fp.mean(0)[:, ::-1], -1)
    s = s[:, ::-1]
    r = np.full((4, len(FPS)), np.nan)  # NaN: ese nivel queda fuera de la curva medida
    for c in range(4):
        for j, f in enumerate(FPS):
            k = np.searchsorted(x[c], f, side='right')  # primer umbral que se pasa de f
            if k == 0:
                continue
            if k == len(x[c]):
                if x[c, -1] == f:
                    r[c, j] = s[c, -1]
                continue
            w = (f - x[c, k - 1]) / (x[c, k] - x[c, k - 1])
            r[c, j] = s[c, k - 1] + w * (s[c, k] - s[c, k - 1])
    return np.vstack([r, r.mean(0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--b', nargs='+', help='segundo grupo de semillas')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    items = load_items('configs/splits/seg_v2_val.csv', ('ddr', 'idrid'))
    R = {r: run_counts(r, items) for r in a.runs + (a.b or [])}
    tab = lambda v: {k: dict(zip(map(str, FPS), np.round(x, 4).tolist()))  # noqa: E731
                     for k, x in zip(LESIONS + ['media'], v)}
    rep = {'n': len(items), 'fp_por_imagen': FPS,
           'sensibilidad': {r: tab(sens_at(*v)) for r, v in R.items()}, 'dif_con_ic95': {}}
    if a.b:
        m = lambda g, i: np.mean([sens_at(*(x[i] for x in R[r])) for r in g], 0)  # noqa: E731
        i0 = np.arange(len(items))
        rep |= {'grupo_A': a.runs, 'grupo_B': a.b,
                'promedio': {'A': tab(m(a.runs, i0)), 'B': tab(m(a.b, i0))}}
        lo, hi = bootstrap(lambda i: m(a.b, i) - m(a.runs, i), len(items))
        rep['dif_con_ic95']['B - A'] = {
            'dif': tab(m(a.b, i0) - m(a.runs, i0)), 'lo': tab(lo), 'hi': tab(hi)}
    A = R[a.runs[0]]
    for r in [] if a.b else a.runs[1:]:
        f = lambda i, B=R[r]: sens_at(*(x[i] for x in B)) - sens_at(*(x[i] for x in A))  # noqa: E731
        lo, hi = bootstrap(f, len(items))
        rep['dif_con_ic95'][f'{r} - {a.runs[0]}'] = {
            'dif': tab(f(np.arange(len(items)))), 'lo': tab(lo), 'hi': tab(hi)}
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    for r, v in rep['sensibilidad'].items():
        print(r, *(f'{k}: {list(x.values())}' for k, x in v.items()), sep='\n  ')
    for r, v in rep['dif_con_ic95'].items():
        print(r, *(f"{k}: {[(d, l, h) for d, l, h in zip(*(v[q][k].values() for q in ('dif', 'lo', 'hi')))]}"
                   for k in v['dif']), sep='\n  ')


if __name__ == '__main__':
    main()
