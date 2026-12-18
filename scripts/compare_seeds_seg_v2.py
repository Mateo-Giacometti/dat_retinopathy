"""Compara dos grupos de corridas promediando la AUPR de sus semillas (val).

IC 95 % por bootstrap pareado de imagenes; el desvio entre semillas va aparte.
Uso: python scripts/compare_seeds_seg_v2.py --a RUN [RUN ...] --b RUN [RUN ...] --out x.json
     --conjunto ddr|idrid|tjdr_uwf limita a un dataset (por defecto DDR + IDRiD)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.seg_v2 import LESIONS  # noqa: E402
from src.seg_metrics import aupr, bootstrap  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--a', nargs='+', required=True)
ap.add_argument('--b', nargs='+', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--conjunto', default='objetivo', choices=['objetivo', 'ddr', 'idrid', 'tjdr_uwf'])
a = ap.parse_args()
Z = {r: np.load(ROOT / 'checkpoints' / r / 'val_hist.npz') for r in a.a + a.b}
names = Z[a.a[0]]['names']
assert all((z['names'] == names).all() for z in Z.values())
s = Z[a.a[0]]['target'].astype(bool)
if a.conjunto != 'objetivo':
    s = np.array([str(n).split('/')[0] == a.conjunto for n in names])
    assert s.any()
H = {r: z['H'][s] for r, z in Z.items()}


def f(h):
    v = aupr(h.sum(0))
    return np.append(v, np.nanmean(v))


def mean(runs, i):
    return np.mean([f(H[r][i]) for r in runs], 0)


i0 = np.arange(int(s.sum()))
lo, hi = bootstrap(lambda i: mean(a.b, i) - mean(a.a, i), len(i0))
lo2, hi2 = bootstrap(lambda i: mean(a.b, i) - mean(a.a, i), len(i0), q=(1.25, 98.75))
d = mean(a.b, i0) - mean(a.a, i0)
K = LESIONS + ['media']
row = lambda v: dict(zip(K, np.round(v, 4).tolist()))  # noqa: E731
rep = {'metrica': 'AUPR agrupada', 'conjunto': a.conjunto, 'n': len(i0),
       **{g: {'corridas': {r: row(f(H[r])) for r in rs}, 'promedio': row(mean(rs, i0)),
              'desvio_entre_semillas': row(np.std([f(H[r]) for r in rs], 0, ddof=1))
              if len(rs) > 1 else None} for g, rs in (('A', a.a), ('B', a.b))},
       'B_menos_A': {'dif': row(d), 'lo': row(lo), 'hi': row(hi),
                       'lo97.5': row(lo2), 'hi97.5': row(hi2)}}
Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
print(json.dumps({k: rep[k] for k in ('B_menos_A',)} | {g: {k: rep[g][k] for k in ('promedio', 'desvio_entre_semillas')} for g in 'AB'}, ensure_ascii=False, indent=1))
