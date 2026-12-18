"""Resultado de la validacion cruzada R1 / E2 / promedio (BITACORA_SEG_V2.md, Enmienda 3).

Primaria: AUPR agrupada media de las 4 lesiones en DDR + IDRiD, juntando las 5 particiones.
IC 97.5% por bootstrap pareado de ojos (las fotos del mismo ojo se remuestrean juntas).
Se informa tambien por dataset, sin las 65 imagenes de la val original y por particion.

Uso: python scripts/compare_cv5_seg_v2.py [--folds 0 1 2 3 4] --out docs/registro/cv5_seg_v2.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_seg_v2 import MIN_INLIERS  # noqa: E402
from src.data.seg_v2 import LESIONS  # noqa: E402
from src.seg_metrics import aupr, cv_dice  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--folds', type=int, nargs='+', default=list(range(5)))
ap.add_argument('--out', required=True)
a = ap.parse_args()
RUN = {'R1': 'seg_v2_r1_cv{}_s42', 'E2': 'seg_v2_e2_cv{}_s42', 'promedio': 'seg_v2_mix_cv{}'}
H, names, fold = {}, None, None
for k, r in RUN.items():
    Z = [np.load(ROOT / 'checkpoints' / r.format(f) / 'val_hist.npz') for f in a.folds]
    n = np.concatenate([z['names'] for z in Z])
    assert names is None or (n == names).all()
    names, H[k] = n, np.concatenate([z['H'] for z in Z])
    fold = np.concatenate([np.full(len(z['names']), f) for f, z in zip(a.folds, Z)])
assert len(set(names)) == len(names)
ds = np.array([n.split('/')[0] for n in names])
val65 = {f'{d}/{i}' for d, i in pd.read_csv(ROOT / 'configs/splits/seg_v2_val.csv', dtype=str).values}
ojo = {n: n for n in names}
for r in pd.read_csv(ROOT / 'docs/registro/seg_duplicados.csv').itertuples():
    x, y = f'{r.ds_a}/{r.img_a}', f'{r.ds_b}/{r.img_b}'
    if r.inliers >= MIN_INLIERS and x in ojo and y in ojo:
        old, new = ojo[y], ojo[x]
        ojo = {k: new if v == old else v for k, v in ojo.items()}
ojo = np.array([ojo[n] for n in names])


def f(h):
    v = aupr(h.sum(0))
    return np.append(v, np.nanmean(v))


KEY = LESIONS + ['media']
row = lambda v: dict(zip(KEY, np.round(v, 4).tolist()))  # noqa: E731


def bloque(s, B=2000):
    h = {k: x[s] for k, x in H.items()}
    grupos = [np.flatnonzero(ojo[s] == g) for g in np.unique(ojo[s])]
    rng = np.random.default_rng(0)
    R = {k: [] for k in h}
    for _ in range(B):
        i = np.concatenate([grupos[j] for j in rng.integers(0, len(grupos), len(grupos))])
        for k in h:
            R[k].append(f(h[k][i]))
    R = {k: np.array(x) for k, x in R.items()}
    o = {'n': int(s.sum()), 'n_con_lesion': (h['R1'][:, :, 1].sum(-1) > 0).sum(0).tolist(),
         'AUPR': {k: row(f(x)) for k, x in h.items()},
         'Dice_agrupado_cv': {k: row(np.append(d := cv_dice(x), d.mean())) for k, x in h.items()}}
    for k in ('E2', 'promedio'):
        d = R[k] - R['R1']
        o[f'{k}_menos_R1'] = {'dif': row(f(h[k]) - f(h['R1'])),
                              **{n: row(np.nanpercentile(d, q, 0)) for n, q in
                                 (('lo97.5', 1.25), ('hi97.5', 98.75), ('lo95', 2.5), ('hi95', 97.5))}}
    d = R['promedio'] - R['E2']  # exploratoria, agregada despues de ver la CV: solo IC 95%
    o['exploratorio_promedio_menos_E2'] = {'dif': row(f(h['promedio']) - f(h['E2'])),
                                           'lo95': row(np.nanpercentile(d, 2.5, 0)),
                                           'hi95': row(np.nanpercentile(d, 97.5, 0))}
    return o


obj = np.isin(ds, ('ddr', 'idrid'))
viejas = np.array([n in val65 for n in names])
rep = {'particiones': a.folds, 'objetivo': bloque(obj), 'objetivo_sin_val_original': bloque(obj & ~viejas),
       **{d: bloque(ds == d) for d in ('ddr', 'idrid', 'tjdr_uwf')},
       'por_particion_media': {int(k): {m: round(float(f(H[m][obj & (fold == k)])[-1]), 4) for m in H} for k in a.folds}}
Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
for b in ('objetivo', 'objetivo_sin_val_original', 'ddr', 'idrid', 'tjdr_uwf'):
    r = rep[b]
    print(b, r['n'])
    for k, v in r['AUPR'].items():
        print(f'   {k:9s}', *(f'{q} {x:.3f}' for q, x in v.items()), '| Dice', f"{r['Dice_agrupado_cv'][k]['media']:.3f}")
    for k in ('E2', 'promedio'):
        d = r[f'{k}_menos_R1']
        print(f'   {k}-R1  ', *(f"{q} {d['dif'][q]:+.3f} [{d['lo97.5'][q]:+.3f},{d['hi97.5'][q]:+.3f}]" for q in KEY))
    d = r['exploratorio_promedio_menos_E2']
    print('   promedio-E2 (exploratorio)', *(f"{q} {d['dif'][q]:+.3f} [{d['lo95'][q]:+.3f},{d['hi95'][q]:+.3f}]" for q in KEY))
print(rep['por_particion_media'])
