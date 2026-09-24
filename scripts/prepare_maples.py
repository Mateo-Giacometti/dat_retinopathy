"""Integrar MAPLES-DR a seg_fullres (train + val externa, test fijo intacto).

MAPLES-DR (Lepetit-Aimon et al., Sci Data 2024, CC-BY, Figshare):
labels ya descargadas en data/maples/{train,test}/<biomarker>/*.png.
Imagenes: MESSIDOR-1 originales; overlap con nuestras Messidor-2 verificado:
109/138 train, 53/60 test (162/198). Solo pares con imagen local se integran.

Mapeo a nuestros canales [MA, HE, EX, SE]:
  Microaneurysms->MA, Hemorrhages->HE, Exudates->EX, CottonWoolSpots->SE.
  Drusens->fondo (no es RD), Neovascularization->ignorado (fuera de scope),
  RedUncertains/BrightUncertains->ignorados (ambiguos por definicion).
Vasos/OD/OC/Macula no se usan (futura via anatomica).

Salida: seg_fullres/maples/{train,test}/ (test = val externa, NO entra al
CSV de test fijo) + append idempotente a seg_fullres_train.csv.

Cita: Lepetit-Aimon et al., MAPLES-DR, Sci Data 11:914, 2024,
doi:10.1038/s41597-024-03739-6.

Uso: python scripts/prepare_maples.py
"""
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
SRC = os.path.join(ROOT, 'data/maples')
IMG_DIRS = [
    os.path.join(ROOT, 'data/messidor/IMAGES'),
    os.path.join(ROOT, 'data/processed/messidor_512'),
]
OUT = os.path.join(ROOT, 'data/processed/seg_fullres/maples')
TRAIN_CSV = os.path.join(ROOT, 'data/splits/seg_fullres_train.csv')

# biomarker -> nuestro canal
BIOMARKER_CH = {
    'Microaneurysms': 0,
    'Hemorrhages': 1,
    'Exudates': 2,
    'CottonWoolSpots': 3,
}


def find_image(stem):
    for d in IMG_DIRS:
        for ext in ('.png', '.jpg'):
            p = os.path.join(d, stem + ext)
            if os.path.exists(p):
                return p
    return None


def process_split(split):
    diag = pd.read_csv(os.path.join(SRC, split, 'diagnosis.csv'))
    names = [os.path.splitext(str(s))[0] for s in diag['name']]
    done, missing = [], []
    for name in tqdm(names, desc=f'maples/{split}'):
        img_path = find_image(name)
        if img_path is None:
            missing.append(name)
            continue
        img = cv2.imread(img_path)
        if img is None:
            missing.append(name)
            continue
        raw_h, raw_w = img.shape[:2]
        _, (x0, y0, x1, y1) = crop_black_borders(img)
        raw_masks = {}
        for bm, ch in BIOMARKER_CH.items():
            mp = os.path.join(SRC, split, bm, name + '.png')
            if not os.path.exists(mp):
                continue
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            if m.shape[:2] != (raw_h, raw_w):
                m = cv2.resize(m, (raw_w, raw_h), interpolation=cv2.INTER_NEAREST)
            raw_masks[ch] = m
            ys, xs = np.where(m > 0)
            if len(ys):
                x0 = min(x0, int(xs.min()))
                y0 = min(y0, int(ys.min()))
                x1 = max(x1, int(xs.max()) + 1)
                y1 = max(y1, int(ys.max()) + 1)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, raw_w), min(y1, raw_h)
        img_c = apply_clahe_green(img[y0:y1, x0:x1])
        out_img = os.path.join(OUT, split, 'images', f'{name}.jpg')
        os.makedirs(os.path.dirname(out_img), exist_ok=True)
        cv2.imwrite(out_img, img_c, [cv2.IMWRITE_JPEG_QUALITY, 90])
        Hc, Wc = img_c.shape[:2]
        arr = np.zeros((4, Hc, Wc), 'uint8')
        for ch, m in raw_masks.items():
            mc = m[y0:y1, x0:x1]
            if mc.shape[:2] != (Hc, Wc):
                mc = cv2.resize(mc, (Wc, Hc), interpolation=cv2.INTER_NEAREST)
            arr[ch] = (mc > 0).astype('uint8')
        out_mask = os.path.join(OUT, split, 'masks', f'{name}.npy')
        os.makedirs(os.path.dirname(out_mask), exist_ok=True)
        np.save(out_mask, arr)
        done.append(name)
    print(f'{split}: {len(done)} ok, {len(missing)} sin imagen local')
    return done


def main():
    tr = process_split('train')
    te = process_split('test')  # val externa; no toca el CSV de test fijo
    df = pd.read_csv(TRAIN_CSV)
    have = set(df[df['dataset'] == 'maples']['image'])
    new = [{'image': n, 'dataset': 'maples'} for n in tr if n not in have]
    if new:
        df = pd.concat([df, pd.DataFrame(new)], ignore_index=True)
        df.to_csv(TRAIN_CSV, index=False)
    print(f'CSV train: {len(df)} filas (maples nuevas: {len(new)})')


if __name__ == '__main__':
    main()
