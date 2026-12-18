"""Compara dos juegos de logits sobre EyePACS val con el procedimiento de la fase 1.

Cada brazo es archivo.npz[:ojos][:tta]. "ojos" suma los logits del otro ojo (K3) y "tta"
promedia las vistas espejadas. Ver docs/BITACORA_CLASIFICACION.md.

Uso: python scripts/cls_compare.py --a X.npz:ojos --b X.npz:ojos:tta --out docs/registro/y.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cls_fusion_cv import K, NAMES, cv_probs, decide, multinomial, stats  # noqa: E402


def entrada(spec, names, otro):
    f, *op = spec.split(':')
    z = np.load(f)
    assert (z['image'] == names).all()
    L = z['logits'].astype(float)
    L = L.mean(1) if 'tta' in op else L[:, 0]
    return np.c_[L, L[otro]] if 'ojos' in op else L


def otro_ojo(names):
    s = pd.Series(names).str.rsplit('_', n=1)
    pac, ojo = s.str[0].values, s.str[1].values
    idx = {k: i for i, k in enumerate(zip(pac, ojo))}
    return pac, np.array([idx[p, 'left' if o == 'right' else 'right'] for p, o in zip(pac, ojo)])


def comparar(y, PA, PB, grupo, B=2000):
    tab = lambda x: dict(zip(NAMES, np.round(x, 4).tolist()))  # noqa: E731
    one = np.ones(len(y))
    u, g = np.unique(grupo, return_inverse=True)
    rng = np.random.default_rng(0)
    R = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[g].astype(float)
        R.append([stats(y, PA, w), stats(y, PB, w)])
    R = np.array(R)
    d = R[:, 1] - R[:, 0]
    a, b = stats(y, PA, one), stats(y, PB, one)
    return {'n': len(y), 'grupos': len(u), 'replicas': B, 'A': tab(a), 'B': tab(b),
            'QWK_ic95': {k: np.round(np.percentile(R[:, i, 0], [2.5, 97.5]), 4).tolist() for i, k in enumerate('AB')},
            'B_menos_A': {'dif': tab(b - a), 'lo95': tab(np.percentile(d, 2.5, 0)), 'hi95': tab(np.percentile(d, 97.5, 0))},
            'confusion': {k: np.bincount(y * K + decide(p), minlength=K * K).reshape(K, K).tolist()
                          for k, p in (('A', PA), ('B', PB))}}


def main():
    ap = argparse.ArgumentParser()
    for k in ('--a', '--b', '--out'):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    v = pd.read_csv('data/splits/eyepacs_val.csv')
    names, y = v.image.values.astype(str), v.level.values
    pac, otro = otro_ojo(names)
    PA, PB = (cv_probs(multinomial, entrada(s, names, otro), y, pac) for s in (a.a, a.b))
    rep = {'brazo_A': a.a, 'brazo_B': a.b, **comparar(y, PA, PB, pac)}
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(a.b, 'menos', a.a)
    for k in NAMES:
        x = rep['B_menos_A']
        print(f"  {k:18s} {rep['A'][k]:.4f} -> {rep['B'][k]:.4f}  {x['dif'][k]:+.4f} [{x['lo95'][k]:+.4f}, {x['hi95'][k]:+.4f}]")


if __name__ == '__main__':
    main()
