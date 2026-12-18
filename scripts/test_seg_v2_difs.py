"""Diferencias pareadas de AUPR en test (descriptivas; el sistema ya estaba elegido).

Solo AUPR, que no depende de umbrales. Bootstrap pareado por imagen, 1000 replicas (protocolo v2).
Uso: python scripts/test_seg_v2_difs.py --out docs/registro/test_seg_v2.json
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

RUN = {'R1': 'seg_v2_r1_s42', 'E2': 'seg_v2_e2_s42', 'sistema': 'seg_v2_sistema_r1e2'}
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
a = ap.parse_args()
Z = {k: np.load(ROOT / 'checkpoints' / r / 'test_hist.npz') for k, r in RUN.items()}
names = Z['R1']['names']
assert all((z['names'] == names).all() and z['target'].all() for z in Z.values())
H = {k: z['H'] for k, z in Z.items()}
ds = np.array([n.split('/')[0] for n in names])
f = lambda h: np.append(aupr(h.sum(0)), np.nanmean(aupr(h.sum(0))))  # noqa: E731
row = lambda v: dict(zip(LESIONS + ['media'], np.round(v, 4).tolist()))  # noqa: E731
rep = {}
for g, s in (('test', ds == ds), ('ddr', ds == 'ddr'), ('idrid', ds == 'idrid')):
    h = {k: x[s] for k, x in H.items()}
    rep[g] = {'n': int(s.sum()), 'AUPR': {k: row(f(x)) for k, x in h.items()}}
    for b, r in (('sistema', 'R1'), ('sistema', 'E2'), ('E2', 'R1')):
        lo, hi = bootstrap(lambda i: f(h[b][i]) - f(h[r][i]), int(s.sum()))
        rep[g][f'{b}_menos_{r}'] = {'dif': row(f(h[b]) - f(h[r])), 'lo95': row(lo), 'hi95': row(hi)}
Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
for g, v in rep.items():
    print(g, v['n'], {k: x['media'] for k, x in v['AUPR'].items()})
    for k, d in v.items():
        if 'menos' in k:
            print('  ', k, {q: (d['dif'][q], d['lo95'][q], d['hi95'][q]) for q in d['dif']})
