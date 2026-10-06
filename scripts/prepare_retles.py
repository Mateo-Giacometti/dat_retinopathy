"""Integrar Retinal-Lesions a seg_fullres (todo a train, test fijo intacto).

Fuente: Retinal-Lesions (Wei et al., ICPR 2020), acceso aprobado por
Prof. Xirong Li (RUC AIMC-Lab) para esta tesis (uso academico, prohibida
redistribucion). Vive en data/retles/. FGADR Seg-set (Zhou et al., IIAI)
es OTRO dataset, aun pendiente de respuesta: no confundir.

Mapeo: microaneurysm->MA(0), retinal_hemorrhage->HE(1),
hard_exudate->EX(2), cotton_wool_spots->SE(3).
Ignorados (fuera de scope): neovascularization, preretinal/vitreous
hemorrhage, fibrous_proliferation.
Filtro: pixeles con valor 127 = anotaciones fuera de guia AAO (documentado
en su README) -> se tratan como fondo. Solo m==255 cuenta como lesion.
Caveat MAPLES-DR: anotaciones en clusters gruesos -> calidad train-only.

Salida: seg_fullres/retles/train + append idempotente a seg_fullres_train.csv.

Cita oficial (mail de aprobacion): Wei et al., Learn to Segment Retinal Lesions
and Beyond, ICPR 2020, pp. 7403-7410, doi:10.1109/ICPR48806.2021.9412088.

Uso: python scripts/prepare_retles.py [--qc]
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
SRC = os.path.join(ROOT, 'data/retles')
OUT = os.path.join(ROOT, 'data/processed/seg_fullres/retles/train')
TRAIN_CSV = os.path.join(ROOT, 'data/splits/seg_fullres_train.csv')

LESION2CH = {
    'microaneurysm': 0,
    'retinal_hemorrhage': 1,
    'hard_exudate': 2,
    'cotton_wool_spots': 3,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qc', action='store_true')
    args = ap.parse_args()

    img_dir = os.path.join(SRC, 'images_896x896')
    seg_dir = os.path.join(SRC, 'lesion_segs_896x896')
    files = sorted(f for f in os.listdir(img_dir) if f.endswith('.jpg'))
    done, n127 = [], 0
    for f in tqdm(files, desc='retles'):
        stem = os.path.splitext(f)[0]
        img = cv2.imread(os.path.join(img_dir, f))
        if img is None:
            continue
        raw_h, raw_w = img.shape[:2]
        _, (x0, y0, x1, y1) = crop_black_borders(img)
        raw_masks = {}
        mdir = os.path.join(seg_dir, stem)
        for lesion, ch in LESION2CH.items():
            mp = os.path.join(mdir, lesion + '.png')
            if not os.path.exists(mp):
                continue
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            if (m == 127).any():
                n127 += 1
            if m.shape[:2] != (raw_h, raw_w):
                m = cv2.resize(m, (raw_w, raw_h), interpolation=cv2.INTER_NEAREST)
            raw_masks[ch] = (m == 255).astype('uint8')
        if raw_masks:
            union = np.stack([raw_masks.get(c, np.zeros((raw_h, raw_w), 'uint8'))
                              for c in range(4)], axis=0)
            ys, xs = np.where(union.any(axis=0))
            if len(ys):
                x0 = min(x0, int(xs.min()))
                y0 = min(y0, int(ys.min()))
                x1 = max(x1, int(xs.max()) + 1)
                y1 = max(y1, int(ys.max()) + 1)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, raw_w), min(y1, raw_h)
        img_c = apply_clahe_green(img[y0:y1, x0:x1])
        out_img = os.path.join(OUT, 'images', f'{stem}.jpg')
        os.makedirs(os.path.dirname(out_img), exist_ok=True)
        cv2.imwrite(out_img, img_c, [cv2.IMWRITE_JPEG_QUALITY, 90])
        Hc, Wc = img_c.shape[:2]
        arr = np.zeros((4, Hc, Wc), 'uint8')
        for ch, m in raw_masks.items():
            mc = m[y0:y1, x0:x1]
            if mc.shape != (Hc, Wc):
                mc = cv2.resize(mc, (Wc, Hc), interpolation=cv2.INTER_NEAREST)
            arr[ch] = mc
        out_mask = os.path.join(OUT, 'masks', f'{stem}.npy')
        os.makedirs(os.path.dirname(out_mask), exist_ok=True)
        np.save(out_mask, arr)
        done.append(stem)
    print(f'procesadas: {len(done)} (masks con px127 filtrados: {n127})')

    if args.qc:
        qcdir = os.path.join(SRC, '_qc')
        os.makedirs(qcdir, exist_ok=True)
        shown = 0
        for n in done:
            a = np.load(os.path.join(OUT, 'masks', f'{n}.npy'))
            if not a[0].any():
                continue
            img = cv2.imread(os.path.join(OUT, 'images', f'{n}.jpg'))
            ov = img.copy()
            ov[a[0] > 0] = (ov[a[0] > 0] * 0.4 + np.array([255, 0, 0]) * 0.6).astype('uint8')
            cv2.imwrite(os.path.join(qcdir, f'overlay_{n}.png'), ov)
            shown += 1
            if shown == 2:
                break
        print(f'overlays -> {qcdir}/')

    df = pd.read_csv(TRAIN_CSV)
    have = set(df[df['dataset'] == 'retles']['image'])
    new = [{'image': n, 'dataset': 'retles'} for n in done if n not in have]
    if new:
        df = pd.concat([df, pd.DataFrame(new)], ignore_index=True)
        df.to_csv(TRAIN_CSV, index=False)
    print(f'CSV train: {len(df)} filas (retles nuevas: {len(new)})')


if __name__ == '__main__':
    main()
