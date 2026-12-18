"""Variante contra referencia en la CV de 5 particiones (AUPR y, si estan, FROC). Solo val, no test.

Primaria: AUPR agrupada media de las 4 lesiones en DDR + IDRiD (435 imagenes no vistas),
variante menos referencia, IC 95% por bootstrap pareado de ojos (2000 replicas). Se informa
tambien por lesion, por dataset, sin las 65 de la val original y por particion.
Las corridas de cada particion se buscan como checkpoints/<patron con {}>/val_hist.npz.

Uso: python scripts/compare_cv5_variante.py --ref seg_v2_e2_cv{}_s42 --var seg_v2_el_cv{}_s42 \
       --out docs/registro/cv5_EL_vs_E2.json [--froc]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from scripts.prepare_seg_v2 import MIN_INLIERS  # noqa: E402
from src.data.seg_v2 import LESIONS  # noqa: E402
from src.seg_metrics import aupr, cv_dice  # noqa: E402

KEY = LESIONS + ['media']
row = lambda v: dict(zip(KEY, np.round(v, 4).tolist()))  # noqa: E731


def f(h):
    v = aupr(h.sum(0))
    return np.append(v, np.nanmean(v))


def ojos(names):
    """Grupo por ojo: fotos del mismo ojo (duplicados detectados) van juntas al bootstrap."""
    ojo = {n: n for n in names}
    for r in pd.read_csv(ROOT / 'docs/registro/seg_duplicados.csv').itertuples():
        x, y = f'{r.ds_a}/{r.img_a}', f'{r.ds_b}/{r.img_b}'
        if r.inliers >= MIN_INLIERS and x in ojo and y in ojo:
            old, new = ojo[y], ojo[x]
            ojo = {k: new if v == old else v for k, v in ojo.items()}
    return np.array([ojo[n] for n in names])


def boot(fn, ojo, B=2000):
    grupos = [np.flatnonzero(ojo == g) for g in np.unique(ojo)]
    rng = np.random.default_rng(0)
    v = np.array([fn(np.concatenate([grupos[j] for j in rng.integers(0, len(grupos), len(grupos))]))
                  for _ in range(B)])
    return np.nanpercentile(v, 2.5, 0), np.nanpercentile(v, 97.5, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--var', required=True)
    ap.add_argument('--folds', type=int, nargs='+', default=list(range(5)))
    ap.add_argument('--froc', action='store_true', help='usa val_froc.npz de cada particion')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    H, names, fold = {}, None, None
    for k, pat in (('ref', a.ref), ('var', a.var)):
        Z = [np.load(ROOT / 'checkpoints' / pat.format(q) / 'val_hist.npz') for q in a.folds]
        n = np.concatenate([z['names'] for z in Z])
        assert names is None or (n == names).all()
        names, H[k] = n, np.concatenate([z['H'] for z in Z])
        fold = np.concatenate([np.full(len(z['names']), q) for q, z in zip(a.folds, Z)])
    assert len(set(names)) == len(names)
    ds = np.array([n.split('/')[0] for n in names])
    val65 = {f'{d}/{i}' for d, i in pd.read_csv(ROOT / 'configs/splits/seg_v2_val.csv', dtype=str).values}
    viejas = np.array([n in val65 for n in names])
    ojo = ojos(names)
    obj = np.isin(ds, ('ddr', 'idrid'))
    rep = {'ref': a.ref, 'var': a.var, 'particiones': a.folds}
    for g, s in (('objetivo', obj), ('objetivo_sin_val_original', obj & ~viejas),
                 ('ddr', ds == 'ddr'), ('idrid', ds == 'idrid'), ('tjdr_uwf', ds == 'tjdr_uwf')):
        h = {k: x[s] for k, x in H.items()}
        lo, hi = boot(lambda i: f(h['var'][i]) - f(h['ref'][i]), ojo[s])
        rep[g] = {'n': int(s.sum()), 'AUPR': {k: row(f(x)) for k, x in h.items()},
                  'Dice_agrupado_cv': {k: row(np.append(d := cv_dice(x), d.mean())) for k, x in h.items()},
                  'var_menos_ref': {'dif': row(f(h['var']) - f(h['ref'])), 'lo95': row(lo), 'hi95': row(hi)}}
    rep['por_particion_media'] = {int(q): {k: round(float(f(H[k][obj & (fold == q)])[-1]), 4) for k in H}
                                  for q in a.folds}
    if a.froc:
        from froc_seg_v2 import FPS, sens_at
        C = {}
        for k, pat in (('ref', a.ref), ('var', a.var)):
            Z = [np.load(ROOT / 'checkpoints' / pat.format(q) / 'val_froc.npz') for q in a.folds]
            assert (np.concatenate([z['names'] for z in Z]) == names[obj]).all()
            C[k] = [np.concatenate([z[x] for z in Z]) for x in ('n', 'det', 'fp')]
        m = lambda k, i: (lambda r: np.hstack([r, r.mean(1, keepdims=True)]))(  # noqa: E731
            sens_at(*(x[i] for x in C[k])))
        i0 = np.arange(int(obj.sum()))
        lo, hi = boot(lambda i: m('var', i) - m('ref', i), ojo[obj])
        tab = lambda v: {k: dict(zip([*map(str, FPS), 'media'], np.round(x, 4).tolist()))  # noqa: E731
                         for k, x in zip(KEY, v)}
        rep['froc_objetivo'] = {'ref': tab(m('ref', i0)), 'var': tab(m('var', i0)),
                                'var_menos_ref': {'dif': tab(m('var', i0) - m('ref', i0)),
                                                  'lo95': tab(lo), 'hi95': tab(hi)}}
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    for g in ('objetivo', 'objetivo_sin_val_original', 'ddr', 'idrid', 'tjdr_uwf'):
        r = rep[g]
        d = r['var_menos_ref']
        print(g, r['n'], 'ref', r['AUPR']['ref']['media'], 'var', r['AUPR']['var']['media'])
        print('   var-ref', *(f"{q} {d['dif'][q]:+.3f} [{d['lo95'][q]:+.3f},{d['hi95'][q]:+.3f}]" for q in KEY))
    print(rep['por_particion_media'])
    if a.froc:
        d = rep['froc_objetivo']['var_menos_ref']
        print('FROC var-ref (media de FP)', {q: (d['dif'][q]['media'], d['lo95'][q]['media'], d['hi95'][q]['media'])
                                             for q in KEY})


if __name__ == '__main__':
    main()
