"""Prepara IDRiD para Deform-CAM y segmentacion.

Procesa imagen + mascaras CON LA MISMA transformacion geometrica (crop de
bordes negros + resize 512) para garantizar alineacion pixel-perfecta:
  - Imagenes: crop + resize + CLAHE verde (misma pipeline que entrenamiento)
  - Mascaras por tipo (MA, HE, HE duros, HE blandos; EXCLUYE disco optico):
    crop + resize NEAREST + binarizar > 0
  - Mascara union de lesiones (OR de las 4)
  - Cruza con el CSV de grading (IDRiD_001 -> IDRiD_01) y escribe
    data/splits/idrid_seg.csv (image, level)

Uso:
    python scripts/prepare_idrid.py
"""
import os
import re
import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG_ROOT = os.path.join(ROOT, 'data/idrid/A. Segmentation')
GRAD_TRAIN_CSV = os.path.join(ROOT, 'data/idrid/B. Disease Grading/2. Groundtruths',
                              'a. IDRiD_Disease Grading_Training Labels.csv')
GRAD_TEST_CSV = os.path.join(ROOT, 'data/idrid/B. Disease Grading/2. Groundtruths',
                             'b. IDRiD_Disease Grading_Testing Labels.csv')
OUT_IMG = os.path.join(ROOT, 'data/processed/idrid_512')
OUT_MASK = os.path.join(ROOT, 'data/processed/idrid_masks_512')
OUT_SPLIT = os.path.join(ROOT, 'data/splits/idrid_seg.csv')
SIZE = 512

# carpetas en disco tienen prefijo numerico: '1. Microaneurysms', etc.
LESION_TYPES = ['1. Microaneurysms', '2. Haemorrhages', '3. Hard Exudates', '4. Soft Exudates']
# sufijos reales de las mascaras: EX = exudados duros, SE = blandos (escasos:
# solo existen en imagenes con esa lesion)
LESION_KEYS = ['MA', 'HE', 'EX', 'SE']


def crop_black_borders(img, thresh=10, pad_frac=0.02):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > thresh
    if mask.sum() < 100:
        return img, (0, 0, img.shape[1], img.shape[0])
    coords = cv2.findNonZero(mask.astype('uint8'))
    x, y, w, h = cv2.boundingRect(coords)
    pad = int(max(w, h) * pad_frac)
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1 = min(x + w + pad, img.shape[1])
    y1 = min(y + h + pad, img.shape[0])
    return img[y0:y1, x0:x1], (x0, y0, x1, y1)


def apply_clahe_green(img, clip_limit=2.0, tile=8):
    b, g, r = cv2.split(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    g = clahe.apply(g)
    return cv2.merge([b, g, r])


def crop_mask(mask, box):
    x0, y0, x1, y1 = box
    return mask[y0:y1, x0:x1]


def load_grading(csv_path):
    """Carga un CSV de grading y normaliza IDRiD_001 -> IDRiD_01.

    IMPORTANTE: train y test tienen IDs superpuestos (ambos empiezan en 001).
    Se deben mapear contra el split correcto de segmentacion; concatenarlos
    produce colisiones y labels incorrectos.
    """
    df = pd.read_csv(csv_path)
    df = df.iloc[:, :2]
    df.columns = ['image', 'level']
    df['image'] = df['image'].str.replace(r'^IDRiD_0+', 'IDRiD_', regex=True)
    df['image'] = df['image'].apply(lambda s: f'IDRiD_{int(s.split("_")[1]):02d}')
    dup = df['image'].duplicated().sum()
    if dup:
        raise ValueError(f'{csv_path}: {dup} IDs duplicados tras normalizar')
    return dict(zip(df['image'], df['level']))


def process_one(name, split, grad_level):
    img_dir = os.path.join(SEG_ROOT, '1. Original Images', f'{split} Set')
    mask_dir = os.path.join(SEG_ROOT, '2. All Segmentation Groundtruths', f'{split} Set')

    img = cv2.imread(os.path.join(img_dir, f'{name}.jpg'))
    if img is None:
        return None
    img_cropped, box = crop_black_borders(img)
    img_r = cv2.resize(img_cropped, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img_r = apply_clahe_green(img_r)
    cv2.imwrite(os.path.join(OUT_IMG, f'{name}.jpg'), img_r,
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    union = None
    for key, folder in zip(LESION_KEYS, LESION_TYPES):
        mask_path = os.path.join(mask_dir, folder, f'{name}_{key}.tif')
        if not os.path.exists(mask_path):
            continue  # mascara ausente (normal para SE: solo en imagenes con la lesion)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        # la mascara puede tener distinta resolucion que la imagen: ajustar
        if mask.shape[:2] != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        mask = crop_mask(mask, box)
        mask = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype('uint8')
        out_dir = os.path.join(OUT_MASK, key)
        os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(os.path.join(out_dir, f'{name}.png'), mask * 255)
        union = mask if union is None else cv2.bitwise_or(union, mask)

    if union is not None:
        os.makedirs(os.path.join(OUT_MASK, 'ALL'), exist_ok=True)
        cv2.imwrite(os.path.join(OUT_MASK, 'ALL', f'{name}.png'), union * 255)

    return {'image': name, 'level': grad_level, 'split': split.lower()}


def main():
    levels = {
        'a. Training': load_grading(GRAD_TRAIN_CSV),
        'b. Testing': load_grading(GRAD_TEST_CSV),
    }

    os.makedirs(OUT_IMG, exist_ok=True)
    rows = []
    for split in ('a. Training', 'b. Testing'):
        img_dir = os.path.join(SEG_ROOT, '1. Original Images', f'{split} Set')
        names = sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith('.jpg'))
        for name in tqdm(names, desc=f'{split}'):
            level = levels[split].get(name)
            if level is None:
                print(f'  WARNING: {name} sin grado en CSV, nivel=NaN')
            row = process_one(name, split, level)
            if row:
                rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_SPLIT, index=False)
    print(f'\nimagenes procesadas: {len(out)} -> {OUT_IMG}')
    print(f'mascaras -> {OUT_MASK} (MA, HE, EX, SE, ALL)')
    print('dist grados:', out['level'].value_counts().sort_index().tolist())
    print(f'split csv -> {OUT_SPLIT}')


if __name__ == '__main__':
    main()
