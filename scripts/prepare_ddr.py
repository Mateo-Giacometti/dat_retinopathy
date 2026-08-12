"""Prepara el subconjunto de segmentacion de DDR (608 imagenes con mascaras).

Imagen + mascaras con la MISMA transformacion geometrica (crop + resize 512):
  - imagenes -> data/processed/ddr_seg_512/
  - mascaras por tipo (MA, HE, EX, SE) + union -> data/processed/ddr_masks_512/

Uso:
    python scripts/prepare_ddr.py
"""
import os
import sys

import cv2
import numpy as np
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG_ROOT = os.path.join(ROOT, 'data/ddr/full/DDR_dataset/DDR-dataset/lesion_segmentation')
OUT_IMG = os.path.join(ROOT, 'data/processed/ddr_seg_512')
OUT_MASK = os.path.join(ROOT, 'data/processed/ddr_masks_512')
SIZE = 512
TYPES = ['MA', 'HE', 'EX', 'SE']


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


def process_split(split):
    img_dir = os.path.join(SEG_ROOT, split, 'image')
    label_root = os.path.join(SEG_ROOT, split, 'label')
    names = sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith('.jpg'))
    ok, missing = 0, []
    for name in tqdm(names, desc=f'DDR {split}'):
        img = cv2.imread(os.path.join(img_dir, f'{name}.jpg'))
        if img is None:
            missing.append(name)
            continue
        img_c, box = crop_black_borders(img)
        img_r = cv2.resize(img_c, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        img_r = apply_clahe_green(img_r)
        cv2.imwrite(os.path.join(OUT_IMG, f'{name}.jpg'), img_r,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

        union = None
        for t in TYPES:
            p = os.path.join(label_root, t, f'{name}.tif')
            if not os.path.exists(p):
                continue
            mask = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            if mask.shape[:2] != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
            mask = cv2.resize(mask[box[1]:box[3], box[0]:box[2]],
                              (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 0).astype('uint8')
            d = os.path.join(OUT_MASK, t)
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f'{name}.png'), mask * 255)
            union = mask if union is None else cv2.bitwise_or(union, mask)
        if union is not None:
            d = os.path.join(OUT_MASK, 'ALL')
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f'{name}.png'), union * 255)
        ok += 1
    print(f'{split}: {ok}/{len(names)} ok, faltantes: {missing[:5]}')


def main():
    os.makedirs(OUT_IMG, exist_ok=True)
    for split in ('train', 'test'):
        process_split(split)
    print(f'imagenes -> {OUT_IMG}')
    print(f'mascaras -> {OUT_MASK} (MA, HE, EX, SE, ALL)')


if __name__ == '__main__':
    main()
