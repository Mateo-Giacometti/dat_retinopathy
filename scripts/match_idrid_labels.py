"""Busca, por contenido, que foto de IDRiD "Disease Grading" es cada una de las
81 de "Segmentation", para asignarle su grado verdadero.

Las dos partes de IDRiD numeran las fotos por separado: IDRiD_29 no es la misma
imagen en una y en otra. prepare_idrid.py las unia por numero; ahora lee
este cruce. La columna grado_usado conserva el grado incorrecto que se uso hasta el
2026-12-17 (configs/splits/idrid_seg_enmienda4_incorrecto.csv).

1) candidatas por correlacion de miniaturas; 2) las 5 mejores se comparan pixel a
pixel a resolucion completa (diferencia media absoluta, niveles de gris).

Uso: python scripts/match_idrid_labels.py --out docs/registro/idrid_etiquetas_por_contenido.csv
"""
import argparse
import glob
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'data/idrid'
PARTES = {'train': ('a. Training Set', 'a. IDRiD_Disease Grading_Training Labels.csv'),
          'test': ('b. Testing Set', 'b. IDRiD_Disease Grading_Testing Labels.csv')}


def files(d):
    return sorted(glob.glob(os.path.join(glob.escape(str(d)), '*.jpg')))


def thumb(p):
    g = cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_8), (96, 64),
                   interpolation=cv2.INTER_AREA).astype('float32')
    v = (g - cv2.GaussianBlur(g, (0, 0), 6)).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-9)


def gray(p):
    return cv2.imread(p, cv2.IMREAD_GRAYSCALE).astype('int16')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    seg = [(k, p) for k, (d, _) in PARTES.items()
           for p in files(R / 'A. Segmentation/1. Original Images' / d)]
    gr, lab = [], {}
    for k, (d, f) in PARTES.items():
        gr += [(k, p) for p in files(R / 'B. Disease Grading/1. Original Images' / d)]
        t = pd.read_csv(R / 'B. Disease Grading/2. Groundtruths' / f).iloc[:, :2]
        lab.update({(k, i): int(g) for i, g in t.values})
    with ThreadPoolExecutor(a.workers) as ex:
        S = np.stack(list(ex.map(lambda x: thumb(x[1]), seg)))
        G = np.stack(list(ex.map(lambda x: thumb(x[1]), gr)))
    C = S @ G.T
    used = pd.read_csv(ROOT / 'configs/splits/idrid_seg_enmienda4_incorrecto.csv').set_index('image').level

    def one(i):
        k, p = seg[i]
        g, md5 = gray(p), hashlib.md5(open(p, 'rb').read()).hexdigest()
        r = []
        for j in np.argsort(-C[i])[:5]:
            q = gray(gr[j][1])
            r.append((float(np.abs(g - q).mean()) if q.shape == g.shape else np.inf, j))
        r.sort()
        (d1, j), (d2, j2) = r[:2]
        n = [(gr[x][0], Path(gr[x][1]).stem) for x in (j, j2)]
        name = Path(p).stem
        return {'seg': name, 'seg_split': k, 'grading': n[0][1], 'grading_split': n[0][0],
                'dif_media': round(d1, 3), 'corr': round(float(C[i, j]), 4),
                'md5_igual': md5 == hashlib.md5(open(gr[j][1], 'rb').read()).hexdigest(),
                'segunda': n[1][1], 'segunda_split': n[1][0], 'dif_media_2': round(d2, 3),
                'corr_max': round(float(C[i].max()), 4),
                'grado': lab[n[0]], 'grado_2': lab[n[1]], 'grado_usado': int(used[name])}
    with ThreadPoolExecutor(a.workers) as ex:
        df = pd.DataFrame(ex.map(one, range(len(seg))))
    df['identificada'] = df.dif_media < 2  # corte: 60 fotos <= 1.4 y la siguiente 3.9
    df['grado_ambiguo'] = (df.identificada & (df.dif_media_2 < 2) & (df.grado != df.grado_2))
    df.to_csv(a.out, index=False)
    pd.set_option('display.width', 250)
    print(df.sort_values('dif_media').to_string())


if __name__ == '__main__':
    main()
