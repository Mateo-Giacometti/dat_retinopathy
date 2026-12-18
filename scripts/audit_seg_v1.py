"""Mide los defectos de la base de segmentacion v1 (evidencia para la tesis).

1. Metrica de validacion: puntaje que obtenia no predecir nada y predecir
   perfecto, con la regla de scripts/train_segmenter.py::validate (solo las 4
   esquinas de la imagen).
2. Recorte: retina perdida por el orden cambiado de cv2.boundingRect.
Solo usa train y validacion. No corre ningun modelo.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_seg_data import crop_black_borders  # noqa: E402
from scripts.prepare_seg_v2 import DATASETS, read_raw  # noqa: E402
from scripts.train_segmenter import dice_per_class  # noqa: E402


def val_old(k):
    m = np.load(ROOT / f'data/processed/seg_fullres/{k[0]}/train/masks/{k[1]}.npy')
    gt = np.argmax(np.concatenate([(m.sum(0) == 0)[None], m]), 0)
    H, W = gt.shape
    r = [np.mean(dice_per_class(np.zeros_like(gt), gt)[1:])]
    for P in (256, 384, 512):
        p = np.zeros_like(gt)
        for y in (0, H - P):
            for x in (0, W - P):
                p[y:y + P, x:x + P] = gt[y:y + P, x:x + P]
        r.append(np.mean(dice_per_class(p, gt)[1:]))
    return r


def crop_old(k):
    cv2.setNumThreads(1)
    img, m = read_raw(*k, False)
    f = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 10
    _, (x0, y0, x1, y1) = crop_black_borders(img)
    solo = 1 - f[y0:y1, x0:x1].sum() / f.sum()
    u = m.any(0)
    fuera = int(u.sum() - u[y0:y1, x0:x1].sum())
    if u.any():  # v1 agrandaba la caja mirando la mascara de referencia
        ys, xs = np.where(u)
        x0, y0 = min(x0, xs.min()), min(y0, ys.min())
        x1, y1 = max(x1, xs.max() + 1), max(y1, ys.max() + 1)
    return k[0], solo, 1 - f[y0:y1, x0:x1].sum() / f.sum(), fuera > 0


def main():
    sp = ROOT / 'data/splits'
    va, tr = (pd.read_csv(sp / f'seg_fullres_{s}.csv') for s in ('val', 'train'))
    va, tr = (list(d[d.dataset.isin(DATASETS)][['dataset', 'image']]
                   .itertuples(index=False, name=None)) for d in (va, tr))
    with Pool(5) as p:
        v = np.mean(p.map(val_old, va), 0)
        c = pd.DataFrame(p.map(crop_old, tr),
                         columns=['dataset', 'perdido_sin_gt', 'perdido', 'lesion_fuera'])
    r = {'validacion_v1': {'n': len(va), 'no_predecir_nada': v[0],
                           'prediccion_perfecta': dict(zip(('256', '384', '512'), v[1:]))},
         'recorte_v1_train_y_val': {d: {
             'n': len(g), 'fov_perdido_medio': g.perdido.mean(), 'fov_perdido_max': g.perdido.max(),
             'imagenes_con_mas_de_5pct_perdido': int((g.perdido > .05).sum()),
             'imagenes_donde_se_agrando_con_la_referencia': int(g.lesion_fuera.sum())}
             for d, g in c.groupby('dataset')}}
    s = json.dumps(r, indent=2, ensure_ascii=False)
    (ROOT / 'docs/registro/auditoria_seg_v1.json').write_text(s)
    print(s)


if __name__ == '__main__':
    main()
