"""Prepara IDRiD para Deform-CAM y segmentacion.

Procesa imagen + mascaras CON LA MISMA transformacion geometrica (crop de
bordes negros + resize 512) para garantizar alineacion pixel-perfecta:
  - Imagenes: crop + resize + CLAHE verde (misma pipeline que entrenamiento)
  - Mascaras por tipo (MA, HE, HE duros, HE blandos; EXCLUYE disco optico):
    crop + resize NEAREST + binarizar > 0
  - Mascara union de lesiones (OR de las 4)
  - Escribe data/splits/idrid_seg.csv (image, level, split) con las 81 fotos; level
    queda vacio en las 22 sin grado confiable (ver load_levels)

Uso:
    python scripts/prepare_idrid.py
    python scripts/prepare_idrid.py --labels-only   # solo el CSV, no toca imagenes
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEG_ROOT = os.path.join(ROOT, 'data/idrid/A. Segmentation')
MATCH_CSV = os.path.join(ROOT, 'docs/registro/idrid_etiquetas_por_contenido.csv')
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


def load_levels():
    """Grado de cada foto de Segmentation, o ausente si no se puede saber.

    IMPORTANTE: Segmentation y Disease Grading numeran las fotos por separado
    (IDRiD_01 es IDRiD_102), asi que NO se pueden unir por numero. El cruce por
    contenido lo hace scripts/match_idrid_labels.py: 59 de 81 tienen un grado unico.
    """
    if not os.path.exists(MATCH_CSV):
        raise FileNotFoundError(f'{MATCH_CSV}: correr antes scripts/match_idrid_labels.py')
    df = pd.read_csv(MATCH_CSV)
    df = df[df['identificada'].astype(bool) & ~df['grado_ambiguo'].astype(bool)]
    if df['seg'].duplicated().any():
        raise ValueError(f'{MATCH_CSV}: imagenes duplicadas')
    return dict(zip(df['seg'], df['grado'].astype(int)))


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
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels-only', action='store_true')
    args = ap.parse_args()
    levels = load_levels()

    os.makedirs(OUT_IMG, exist_ok=True)
    rows = []
    for split in ('a. Training', 'b. Testing'):
        img_dir = os.path.join(SEG_ROOT, '1. Original Images', f'{split} Set')
        names = sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith('.jpg'))
        for name in tqdm(names, desc=f'{split}'):
            level = levels.get(name)
            if args.labels_only:
                row = {'image': name, 'level': level, 'split': split.lower()}
            else:
                row = process_one(name, split, level)
            if row:
                rows.append(row)

    out = pd.DataFrame(rows)
    out['level'] = out['level'].astype('Int64')
    out.to_csv(OUT_SPLIT, index=False)
    if not args.labels_only:
        print(f'\nimagenes procesadas: {len(out)} -> {OUT_IMG}')
        print(f'mascaras -> {OUT_MASK} (MA, HE, EX, SE, ALL)')
    print('grados:', out['level'].value_counts().sort_index().to_dict(),
          '| sin grado confiable:', int(out['level'].isna().sum()))
    print(f'split csv -> {OUT_SPLIT}')


if __name__ == '__main__':
    main()
