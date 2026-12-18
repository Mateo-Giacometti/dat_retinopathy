"""Genera data/processed/seg_v2 y las particiones v2 de segmentacion.

Solo procesa train y validacion. El test (DDR 225 + IDRiD 27) no se lee salvo
con --test, que se usara una unica vez para la evaluacion final.

Uso: python scripts/prepare_seg_v2.py
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_seg_data import (DDR_SEG, IDRID_SEG, TYPE_DIRS_IDRID,  # noqa: E402
                                      apply_clahe_green)
from scripts.prepare_tjdr import SRC as TJDR, decode_mask  # noqa: E402
from src.data.seg_v2 import LESIONS, SEG_ROOT, crop_fov, pack_masks  # noqa: E402

DATASETS = ['ddr', 'idrid', 'tjdr_uwf']
MIN_INLIERS = 12  # ver scripts/audit_seg_duplicates.py


def read_raw(ds, name, test):
    """Imagen original BGR y mascaras (4, H, W) en la misma geometria."""
    if ds == 'tjdr_uwf':
        img = cv2.imread(f'{TJDR}/train/image/{name}.png')
        ann = cv2.imread(f'{TJDR}/train/annotation/{name}.png', cv2.IMREAD_UNCHANGED)
        return img, decode_mask(ann)[0]
    if ds == 'ddr':
        base = Path(DDR_SEG) / ('test' if test else 'train')
        img = cv2.imread(str(base / 'image' / f'{name}.jpg'))
        paths = [base / 'label' / t / f'{name}.tif' for t in LESIONS]
    else:
        sub = 'b. Testing Set' if test else 'a. Training Set'
        base = Path(IDRID_SEG)
        img = cv2.imread(str(base / '1. Original Images' / sub / f'{name}.jpg'))
        paths = [base / '2. All Segmentation Groundtruths' / sub / TYPE_DIRS_IDRID[t]
                 / f'{name}_{t}.tif' for t in LESIONS]
    out = np.zeros((4, *img.shape[:2]), 'uint8')
    for c, p in enumerate(paths):
        if p.exists():  # sin archivo = lesion ausente (convencion de ambos datasets)
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            assert m.shape == img.shape[:2], (p, m.shape, img.shape)
            out[c] = m > 0
    return img, out


def process(job):
    cv2.setNumThreads(1)
    ds, name, test = job
    img, m = read_raw(ds, name, test)
    x0, y0, x1, y1 = crop_fov(img)
    c = m[:, y0:y1, x0:x1]
    for kind in ('images', 'masks'):
        (SEG_ROOT / ds / kind).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SEG_ROOT / ds / 'images' / f'{name}.jpg'),
                apply_clahe_green(img[y0:y1, x0:x1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(SEG_ROOT / ds / 'masks' / f'{name}.png'), pack_masks(c))
    fov = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 10
    r = {'dataset': ds, 'image': name, 'raw_w': img.shape[1], 'raw_h': img.shape[0],
         'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1,
         'fov_perdido': 1 - fov[y0:y1, x0:x1].sum() / max(fov.sum(), 1)}
    for k, t in enumerate(LESIONS):
        r[f'px_{t}'] = int(c[k].sum())
        r[f'px_fuera_{t}'] = int(m[k].sum()) - int(c[k].sum())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true',
                    help='procesa el test fijo (solo para la evaluacion final)')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    sp = ROOT / 'data/splits'
    if a.test:
        df = pd.read_csv(sp / 'seg_fullres_test.csv')
        splits = {'test': df}
    else:
        tr = pd.read_csv(sp / 'seg_fullres_train.csv')
        va = pd.read_csv(sp / 'seg_fullres_val.csv')
        tr, va = (d[d.dataset.isin(DATASETS)] for d in (tr, va))
        key = lambda d: list(zip(d.dataset, d.image))  # noqa: E731
        vk = set(key(va))
        # fuera de train: toda foto del mismo ojo que una de val o test
        dup = pd.read_csv(ROOT / 'docs/registro/seg_duplicados.csv')
        dup = dup[dup.inliers >= MIN_INLIERS]
        drop = set()
        for r in dup.itertuples():
            A, B = (r.ds_a, r.img_a), (r.ds_b, r.img_b)
            if r.split_a == 'train' and r.split_b != 'train':
                drop.add(A)
            if r.split_b == 'train' and r.split_a != 'train':
                drop.add(B)
        tr = tr[[k not in vk and k not in drop for k in key(tr)]]
        print('excluidas de train:', len(drop), sorted(drop))
        splits = {'train': tr, 'val': va}
    rows = []
    for s, d in splits.items():
        jobs = [(ds, n, a.test) for ds, n in zip(d.dataset, d.image)]
        with Pool(a.workers) as p:
            res = p.map(process, jobs, chunksize=4)
        rows += [{'split': s, **r} for r in res]
        out = ROOT / f'configs/splits/seg_v2_{s}.csv'
        d[['dataset', 'image']].sort_values(['dataset', 'image']).to_csv(out, index=False)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / f'docs/registro/seg_v2_recorte{"_test" if a.test else ""}.csv',
             index=False)
    print(R.groupby(['split', 'dataset']).agg(
        n=('image', 'size'), fov_perdido_max=('fov_perdido', 'max'),
        **{f'fuera_{t}': (f'px_fuera_{t}', 'sum') for t in LESIONS}).to_string())


if __name__ == '__main__':
    main()
