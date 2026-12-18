"""Curva FROC de promedios de segmentadores: fotos no vistas de la CV, o val.

Cuenta lesiones detectadas y falsos positivos como froc_seg_v2.py, pero sobre el promedio
de probabilidades de varias corridas. Solo fotos de DDR e IDRiD de train + val; no usa test.

Uso: python scripts/froc_ens_seg_v2.py --modo cv  --out docs/registro/froc_cv5.json
     python scripts/froc_ens_seg_v2.py --modo val --out docs/registro/froc_ENS.json
Los conteos quedan en checkpoints/<combinacion>/val_froc.npz (reanudable).
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from ens_seg_v2 import load_model  # noqa: E402
from froc_seg_v2 import BINS, FPS, count_one, sens_at  # noqa: E402
from src.data.seg_v2 import LESIONS, load_items, read_image, read_mask  # noqa: E402
from src.seg_metrics import bin_of, bootstrap, predict  # noqa: E402

S = (42, 43, 44)
R1, E2 = [f'seg_v2_r1_s{s}' for s in S], [f'seg_v2_e2_s{s}' for s in S]


def counts(comb, csv, peso, limit=None):
    """comb: {nombre: [corridas]} -> {nombre: (n, det, fp)}; una pasada por foto."""
    items = load_items(csv, ('ddr', 'idrid'))[:limit]
    names = np.array([f"{i['dataset']}/{i['image']}" for i in items])
    f = {k: ROOT / 'checkpoints' / k / 'val_froc.npz' for k in comb}
    falta = [k for k in comb if limit or not f[k].exists()]
    M = {r: load_model(ROOT / 'checkpoints' / r / peso) for r in sorted({r for k in falta for r in comb[k]})}
    R = {k: [] for k in falta}
    with ThreadPoolExecutor(4) as ex:
        for j, it in enumerate(items if falta else []):
            img, g = read_image(it), read_mask(it)
            P = {r: predict(m, img, patch=512, stride=256, tta=True, size=s) for r, (m, s) in M.items()}
            for k in falta:
                b = bin_of((sum(P[r] for r in comb[k]) / len(comb[k]))[1:]).cpu().numpy().astype('int32')
                R[k].append(list(ex.map(lambda c: count_one(b[c], (g >> c) & 1), range(4))))
            del P
            if (j + 1) % 10 == 0:
                print(f'{csv} {j + 1}/{len(items)}', flush=True)
    out = {}
    for k in comb:
        if k in R:
            v = [np.array([[x[q] for x in r] for r in R[k]]) for q in range(3)]
            if not limit:
                f[k].parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(f[k], n=v[0], det=v[1], fp=v[2], names=names, bins=BINS)
        else:
            z = np.load(f[k])
            assert (z['names'] == names).all() and (z['bins'] == BINS).all()
            v = [z['n'], z['det'], z['fp']]
        out[k] = v
    return out, names


def con_media(s):
    """Agrega una columna: media de los niveles de falsos positivos."""
    return np.hstack([s, s.mean(1, keepdims=True)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modo', choices=('cv', 'val'), required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, help='prueba rapida; no guarda conteos')
    a = ap.parse_args()
    if a.modo == 'cv':
        por = {'R1': [], 'E2': [], 'R1+E2': []}
        names = []
        for k in range(5):
            r, e = f'seg_v2_r1_cv{k}_s42', f'seg_v2_e2_cv{k}_s42'
            c, nm = counts({r: [r], e: [e], f'seg_v2_mix_cv{k}': [r, e]},
                           f'configs/splits/cv5/fold{k}_val.csv', 'final.pt', a.limit)
            for q, v in zip(por, c.values()):
                por[q].append(v)
            names.append(nm)
            if a.limit:
                break
        names = np.concatenate(names)
        G = {q: [[np.concatenate(x) for x in zip(*v)]] for q, v in por.items()}
        pares = [('R1+E2', 'R1'), ('E2', 'R1'), ('R1+E2', 'E2')]  # la ultima, exploratoria (agregada despues)
    else:
        comb = {r: [r] for r in R1} | {'ens_froc_r1x3': R1, 'ens_froc_r1x3_e2x3': R1 + E2}
        c, names = counts(comb, 'configs/splits/seg_v2_val.csv', 'best.pt', a.limit)
        G = {'R1 por separado': [c[r] for r in R1], '3 R1': [c['ens_froc_r1x3']],
             '3 R1 + 3 E2': [c['ens_froc_r1x3_e2x3']]}
        pares = [('3 R1 + 3 E2', '3 R1'), ('3 R1 + 3 E2', 'R1 por separado'), ('3 R1', 'R1 por separado')]
    assert len(set(names)) == len(names)
    m = lambda g, i: con_media(np.mean([sens_at(*(x[i] for x in v)) for v in G[g]], 0))  # noqa: E731
    tab = lambda v: {k: dict(zip([*map(str, FPS), 'media'], np.round(x, 4).tolist()))  # noqa: E731
                     for k, x in zip(LESIONS + ['media'], v)}
    i0 = np.arange(len(names))
    rep = {'modo': a.modo, 'n': len(names), 'fp_por_imagen': FPS,
           'sensibilidad': {g: tab(m(g, i0)) for g in G}, 'dif_con_ic95': {}}
    for b, r in pares:
        d = lambda i: m(b, i) - m(r, i)  # noqa: E731
        lo, hi = bootstrap(d, len(names))
        rep['dif_con_ic95'][f'{b} - {r}'] = {'dif': tab(d(i0)), 'lo': tab(lo), 'hi': tab(hi)}
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    for g, v in rep['sensibilidad'].items():
        print(g, {k: x['media'] for k, x in v.items()})
    for g, v in rep['dif_con_ic95'].items():
        print(g, {k: tuple(v[q][k]['media'] for q in ('dif', 'lo', 'hi')) for k in v['dif']})


if __name__ == '__main__':
    main()
