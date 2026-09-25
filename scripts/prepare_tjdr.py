"""Integrar TJDR a seg_fullres (train + val externa, test fijo intacto).

TJDR (Mao et al., arXiv:2312.15389): 561 fundus (Topcon 2048 + CLARUS 3912 UWF)
con mascara RGB por imagen. Las anotaciones son label_viz de Labelme 5.1.1:
el colormap por defecto mapea label_id -> color, y el paper define
EX(1), HE(2), MA(3), SE(4), fondo 0. Verificado por 3 vias independientes:
  1. Colormap default de Labelme: 1=rojo, 2=verde, 3=amarillo, 4=azul.
  2. Repo tercero jessicayuan1/fundus-image-segmentation (mismo mapeo).
  3. Analisis empirico propio (brillo medio bajo mascara, 712 mascaras):
     rojo R149 > azul R137 > verde R114 ~= amarillo R115, i.e. EX/SE
     brillantes vs HE/MA rojo-oscuros, con tamano de componente consistente
     (MA puntitos). Ruido residual documentado (exposiciones Topcon oscuras
     / error de anotacion).
Mapeo BGR (cv2): rojo (0,0,128)->EX(2), verde (0,128,0)->HE(1),
amarillo (0,128,128)->MA(0), azul (128,0,0)->SE(3). Tolerancia +-10.

Flag de dominio: CLARUS 3912 (UWF 133°) -> dataset 'tjdr_uwf',
Topcon 2048 -> 'tjdr' (ablacion aislada obligatoria antes de mezclar).
Split propio 448/113 -> train / val externa (test fijo intacto).

Cita: Mao et al., TJDR, arXiv:2312.15389 + Mao et al., IEEE TBD 2024
(TJDR-FL). Datos: GitHub NekoPii/TJDR (OneDrive/Drive).

Uso: python scripts/prepare_tjdr.py [--qc]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.prepare_seg_data import (  # noqa: E402
    apply_clahe_green,
    crop_black_borders,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'data/tjdr')
OUT = os.path.join(ROOT, 'data/processed/seg_fullres')
TRAIN_CSV = os.path.join(ROOT, 'data/splits/seg_fullres_train.csv')
TOL = 10

# BGR -> nuestro canal [MA, HE, EX, SE]
COLOR2CH = {
    (0, 128, 128): 0,  # amarillo -> MA
    (0, 128, 0): 1,    # verde -> HE
    (0, 0, 128): 2,    # rojo -> EX
    (128, 0, 0): 3,    # azul -> SE
}


def decode_mask(m):
    """RGB anotacion -> (4,H,W) uint8. Devuelve (arr, frac_sin_mapear)."""
    H, W = m.shape[:2]
    arr = np.zeros((4, H, W), 'uint8')
    claimed = np.zeros((H, W), bool)
    for color, ch in COLOR2CH.items():
        mm = (np.abs(m.astype(int) - np.array(color)) <= TOL).all(axis=2)
        arr[ch] = np.maximum(arr[ch], mm.astype('uint8'))
        claimed |= mm
    fg = (m.sum(axis=2) > 0) & ~claimed
    return arr, float(fg.sum() / max(m.size // 3, 1))


def process_split(split):
    img_dir = os.path.join(SRC, split, 'image')
    ann_dir = os.path.join(SRC, split, 'annotation')
    files = sorted(f for f in os.listdir(img_dir) if f.endswith('.png'))
    done = {'tjdr': [], 'tjdr_uwf': []}
    unmapped = []
    for f in tqdm(files, desc=f'tjdr/{split}'):
        stem = os.path.splitext(f)[0]
        img = cv2.imread(os.path.join(img_dir, f))
        m = cv2.imread(os.path.join(ann_dir, f), cv2.IMREAD_UNCHANGED)
        if img is None or m is None or img.shape[:2] != m.shape[:2]:
            print(f'  AVISO: par incompleto {stem}')
            continue
        arr, frac_un = decode_mask(m)
        unmapped.append(frac_un)
        raw_h, raw_w = img.shape[:2]
        _, (x0, y0, x1, y1) = crop_black_borders(img)
        ys, xs = np.where(arr.any(axis=0))
        if len(ys):
            x0 = min(x0, int(xs.min()))
            y0 = min(y0, int(ys.min()))
            x1 = max(x1, int(xs.max()) + 1)
            y1 = max(y1, int(ys.max()) + 1)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, raw_w), min(y1, raw_h)
        ds = 'tjdr_uwf' if raw_h >= 3000 else 'tjdr'
        out_sub = 'train' if split == 'train' else 'test'
        img_c = apply_clahe_green(img[y0:y1, x0:x1])
        out_img = os.path.join(OUT, ds, out_sub, 'images', f'{stem}.jpg')
        os.makedirs(os.path.dirname(out_img), exist_ok=True)
        cv2.imwrite(out_img, img_c, [cv2.IMWRITE_JPEG_QUALITY, 90])
        Hc, Wc = img_c.shape[:2]
        out = np.zeros((4, Hc, Wc), 'uint8')
        for ch in range(4):
            mc = arr[ch, y0:y1, x0:x1]
            if mc.shape != (Hc, Wc):
                mc = cv2.resize(mc, (Wc, Hc), interpolation=cv2.INTER_NEAREST)
            out[ch] = mc
        out_mask = os.path.join(OUT, ds, out_sub, 'masks', f'{stem}.npy')
        os.makedirs(os.path.dirname(out_mask), exist_ok=True)
        np.save(out_mask, out)
        done[ds].append(stem)
    print(f'{split}: ' + ', '.join(f'{k}={len(v)}' for k, v in done.items()) +
          f' | frac no-mapeada media: {np.mean(unmapped):.5f}')
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qc', action='store_true')
    args = ap.parse_args()

    tr = process_split('train')
    process_split('test')  # val externa; no toca CSV de test fijo

    if args.qc:
        qcdir = os.path.join(SRC, '_qc')
        os.makedirs(qcdir, exist_ok=True)
        for ds in ('tjdr', 'tjdr_uwf'):
            for n in tr[ds]:
                mp = os.path.join(OUT, ds, 'train/masks', f'{n}.npy')
                a = np.load(mp)
                if not a[2].any():
                    continue
                img = cv2.imread(os.path.join(OUT, ds, 'train/images', f'{n}.jpg'))
                ov = img.copy()
                ov[a[2] > 0] = (ov[a[2] > 0] * 0.4 + np.array([0, 0, 255]) * 0.6).astype('uint8')
                cv2.imwrite(os.path.join(qcdir, f'overlay_{n}.png'), ov)
                break
        print(f'overlays -> {qcdir}/')

    df = pd.read_csv(TRAIN_CSV)
    new = []
    for ds in ('tjdr', 'tjdr_uwf'):
        have = set(df[df['dataset'] == ds]['image'])
        new += [{'image': n, 'dataset': ds} for n in tr[ds] if n not in have]
    if new:
        df = pd.concat([df, pd.DataFrame(new)], ignore_index=True)
        df.to_csv(TRAIN_CSV, index=False)
    print(f'CSV train: {len(df)} filas (tjdr nuevas: {len(new)})')


if __name__ == '__main__':
    main()
