"""Particiones de la validacion cruzada de segmentacion (BITACORA_SEG_V2.md, Enmienda 3).

Junta train y val v2; las fotos del mismo ojo quedan en la misma particion y cada dataset
se reparte por igual. No usa test ni las imagenes excluidas por duplicacion.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_seg_v2 import MIN_INLIERS  # noqa: E402

d = pd.concat([pd.read_csv(ROOT / f'configs/splits/seg_v2_{s}.csv') for s in ('train', 'val')],
              ignore_index=True)
d['image'] = d.image.astype(str)
key = {k: i for i, k in enumerate(zip(d.dataset, d.image))}
g = np.arange(len(d))
q = pd.read_csv(ROOT / 'docs/registro/seg_duplicados.csv')
for r in q[q.inliers >= MIN_INLIERS].itertuples():
    a, b = key.get((r.ds_a, str(r.img_a))), key.get((r.ds_b, str(r.img_b)))
    if a is not None and b is not None:
        g[g == g[b]] = g[a]
rng = np.random.default_rng(42)
fold = np.full(len(d), -1)
for ds in sorted(d.dataset.unique()):
    n = np.zeros(5, int)
    gs = [x for x in np.unique(g[d.dataset == ds])]
    rng.shuffle(gs)
    for x in sorted(gs, key=lambda x: -(g == x).sum()):  # primero los grupos grandes
        k = n.argmin()
        fold[g == x] = k
        n[k] += (g == x).sum()
assert (fold >= 0).all() and all(len(set(fold[g == x])) == 1 for x in np.unique(g))
o = ROOT / 'configs/splits/cv5'
o.mkdir(exist_ok=True)
for k in range(5):
    for s, m in (('train', fold != k), ('val', fold == k)):
        d.loc[m, ['dataset', 'image']].to_csv(o / f'fold{k}_{s}.csv', index=False)
print(pd.crosstab(fold, d.dataset), '\nojos con varias fotos:', (np.bincount(g) > 1).sum())
