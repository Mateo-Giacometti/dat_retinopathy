"""Busca imagenes del mismo ojo entre particiones de segmentacion (leakage).

Compara todos los pares de DDR + IDRiD + TJDR-UWF (train/val/test) con SIFT +
RANSAC sobre los vasos. Dos fotos del mismo ojo comparten decenas de
correspondencias geometricamente consistentes; dos ojos distintos, casi
ninguna. Solo lee imagenes: no evalua ningun modelo ni usa las mascaras.

Uso: python scripts/audit_seg_duplicates.py --out docs/registro/seg_duplicados.csv
"""
import argparse
import itertools
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ['ddr', 'idrid', 'tjdr_uwf']
SIDE = 640
F = []


def records():
    sp = ROOT / 'data/splits'
    tr = pd.read_csv(sp / 'seg_fullres_train.csv')
    va = pd.read_csv(sp / 'seg_fullres_val.csv')
    te = pd.read_csv(sp / 'seg_fullres_test.csv')
    val = set(zip(va.dataset, va.image))
    out = [(d, i, 'val' if (d, i) in val else 'train', 'train')
           for i, d in zip(tr.image, tr.dataset) if d in DATASETS]
    return out + [(d, i, 'test', 'test') for i, d in zip(te.image, te.dataset)]


def features(r):
    cv2.setNumThreads(1)
    p = ROOT / f'data/processed/seg_fullres/{r[0]}/{r[3]}/images/{r[1]}.jpg'
    g = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_2)[:, :, 1]
    g = cv2.resize(g, (SIDE, int(SIDE * g.shape[0] / g.shape[1])),
                   interpolation=cv2.INTER_AREA)
    fov = cv2.erode((g > 15).astype('uint8'), np.ones((25, 25), 'uint8'))
    kp, de = cv2.SIFT_create(500, contrastThreshold=0.02).detectAndCompute(g, fov)
    if de is None:
        return np.zeros((0, 2), 'f4'), np.zeros((0, 128), 'f4')
    de = np.sqrt(de / (de.sum(1, keepdims=True) + 1e-7))  # RootSIFT
    return np.float32([k.pt for k in kp]), de.astype('f4')


def inliers(ij):
    (pa, da), (pb, db) = F[ij[0]], F[ij[1]]
    if len(pa) < 10 or len(pb) < 10:
        return 0
    s = da @ db.T
    j = s.argmax(1)
    top = s[np.arange(len(s)), j]
    s[np.arange(len(s)), j] = -1
    ok = (2 - 2 * top) < 0.75 ** 2 * (2 - 2 * s.max(1))
    if ok.sum() < 8:
        return 0
    M, inl = cv2.estimateAffinePartial2D(pa[ok], pb[j[ok]], method=cv2.RANSAC,
                                         ransacReprojThreshold=6)
    if M is None or not 0.5 < np.hypot(M[0, 0], M[1, 0]) < 2:
        return 0
    return int(inl.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/registro/seg_duplicados.csv')
    ap.add_argument('--min-inliers', type=int, default=12)
    ap.add_argument('--workers', type=int, default=14)
    a = ap.parse_args()
    R = records()
    with Pool(a.workers) as p:
        F.extend(p.map(features, R, chunksize=8))
    pairs = list(itertools.combinations(range(len(R)), 2))
    with Pool(a.workers) as p:  # fork: hereda F
        n = np.array(p.map(inliers, pairs, chunksize=2000))
    print('histograma de inliers:', {f'>={t}': int((n >= t).sum())
                                     for t in (8, 10, 12, 15, 20, 30, 50, 100)})
    rows = [(*R[i][:3], *R[j][:3], k) for (i, j), k in zip(pairs, n)
            if k >= a.min_inliers]
    df = pd.DataFrame(rows, columns=['ds_a', 'img_a', 'split_a', 'ds_b', 'img_b',
                                     'split_b', 'inliers'])
    df = df.sort_values('inliers', ascending=False)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby(['ds_a', 'ds_b', 'split_a', 'split_b']).size())


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    main()
