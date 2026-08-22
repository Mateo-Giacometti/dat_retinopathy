"""Re-procesar DDR + IDRiD lesion_segmentation a ALTA RESOLUCION (full-res).

Mantiene la resolucion tras el crop (no baja a 512) para que las microlesiones
sigan siendo 40+ px y no 3-8 px. Guarda:
  data/processed/seg_fullres/{ddr,idrid}/{train,test}/images/*.jpg
                                      /masks/{name}.npy  (4, H, W) uint8

Tambien escribe manifests: data/splits/seg_fullres_{train,test}.csv

Uso: python scripts/prepare_seg_data.py
"""
import os

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DDR_SEG = os.path.join(ROOT, 'data/ddr/full/DDR_dataset/DDR-dataset/lesion_segmentation')
IDRID_SEG = os.path.join(ROOT, 'data/idrid/A. Segmentation')

OUT = os.path.join(ROOT, 'data/processed/seg_fullres')

TYPES = ['MA', 'HE', 'EX', 'SE']
# IDRiD usa prefijo numerico; DDR usa nombre directo
TYPE_DIRS_IDRID = {
    'MA': '1. Microaneurysms',
    'HE': '2. Haemorrhages',
    'EX': '3. Hard Exudates',
    'SE': '4. Soft Exudates',
}
TYPE_DIRS_DDR = {k: k for k in TYPES}
SUFFIX = {'MA': 'MA', 'HE': 'HE', 'EX': 'EX', 'SE': 'SE'}


def crop_black_borders(img, thresh=10, pad_frac=0.02):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > thresh
    if mask.sum() < 100:
        return img, (0, 0, img.shape[1], img.shape[0])
    y, x, w, h = cv2.boundingRect(cv2.findNonZero(mask.astype('uint8')))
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


def _process_split(names, img_dir, label_root, out_ds, type_dirs, dataset):
    """Procesa un split (nombres, dir de imgs, dir base de labels)."""
    for name in tqdm(names, desc=f'{out_ds} (full-res)'):
        img = cv2.imread(os.path.join(img_dir, f'{name}.jpg'))
        if img is None:
            continue
        raw_h, raw_w = img.shape[:2]
        _, box = crop_black_borders(cv2.imread(os.path.join(img_dir, f'{name}.jpg')))
        x0, y0, x1, y1 = box
        # expandir box para incluir lesiones fuera del circulo (borde negro)
        for t in TYPES:
            # DDR: {name}.tif  |  IDRiD: {name}_{SUFFIX}.tif
            if dataset == 'ddr':
                p = os.path.join(label_root, type_dirs[t], f'{name}.tif')
            else:
                p = os.path.join(label_root, type_dirs[t], f'{name}_{SUFFIX[t]}.tif')
            if not os.path.exists(p):
                continue
            m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            if m.shape[:2] != (raw_h, raw_w):
                m = cv2.resize(m, (raw_w, raw_h), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.where(m > 0)
            if len(ys):
                x0 = min(x0, int(xs.min()))
                y0 = min(y0, int(ys.min()))
                x1 = max(x1, int(xs.max()) + 1)
                y1 = max(y1, int(ys.max()) + 1)
        # clamp y recortar
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, raw_w), min(y1, raw_h)
        img_cropped = img[y0:y1, x0:x1]
        img_cropped = apply_clahe_green(img_cropped)
        out_img = os.path.join(OUT, out_ds, 'images', f'{name}.jpg')
        os.makedirs(os.path.dirname(out_img), exist_ok=True)
        cv2.imwrite(out_img, img_cropped, [cv2.IMWRITE_JPEG_QUALITY, 90])

        Hc, Wc = img_cropped.shape[:2]
        masks = []
        for t in TYPES:
            if dataset == 'ddr':
                p = os.path.join(label_root, type_dirs[t], f'{name}.tif')
            else:
                p = os.path.join(label_root, type_dirs[t], f'{name}_{SUFFIX[t]}.tif')
            if not os.path.exists(p):
                masks.append(np.zeros((Hc, Wc), 'uint8'))
                continue
            m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if m is None:
                masks.append(np.zeros((Hc, Wc), 'uint8'))
                continue
            if m.shape[:2] != (raw_h, raw_w):
                m = cv2.resize(m, (raw_w, raw_h), interpolation=cv2.INTER_NEAREST)
            m = m[y0:y1, x0:x1]
            if m.shape[:2] != (Hc, Wc):
                m = cv2.resize(m, (Wc, Hc), interpolation=cv2.INTER_NEAREST)
            masks.append((m > 0).astype('uint8'))

        arr = np.stack(masks, axis=0)  # (4, Hc, Wc)
        out_mask = os.path.join(OUT, out_ds, 'masks', f'{name}.npy')
        os.makedirs(os.path.dirname(out_mask), exist_ok=True)
        np.save(out_mask, arr)
    return names


def main():
    # collect full-res splits
    all_names = {'ddr': {}, 'idrid': {}}

    # DDR (label dirs sin prefijo: MA, HE, EX, SE; archivos {name}.tif)
    for split in ('train', 'test'):
        img_dir = os.path.join(DDR_SEG, split, 'image')
        label_root = os.path.join(DDR_SEG, split, 'label')
        if not os.path.isdir(img_dir):
            continue
        names = sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith('.jpg'))
        _process_split(names, img_dir, label_root, f'ddr/{split}', TYPE_DIRS_DDR, 'ddr')
        all_names['ddr'][split] = names

    # IDRiD (label dirs con prefijo numerico; archivos {name}_{MA,HE,EX,SE}.tif)
    for split, img_sub, lbl_sub in [
        ('train', '1. Original Images/a. Training Set',
         '2. All Segmentation Groundtruths/a. Training Set'),
        ('test', '1. Original Images/b. Testing Set',
         '2. All Segmentation Groundtruths/b. Testing Set'),
    ]:
        img_dir = os.path.join(IDRID_SEG, img_sub)
        label_root = os.path.join(IDRID_SEG, lbl_sub)
        names = sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith('.jpg'))
        _process_split(names, img_dir, label_root, f'idrid/{split}', TYPE_DIRS_IDRID, 'idrid')
        all_names['idrid'][split] = names

    os.makedirs(os.path.join(ROOT, 'data/splits'), exist_ok=True)
    train = []
    for ds in ('ddr', 'idrid'):
        for n in all_names[ds].get('train', []):
            train.append({'image': n, 'dataset': ds})
    pd.DataFrame(train).to_csv(os.path.join(ROOT, 'data/splits/seg_fullres_train.csv'), index=False)
    print(f'\ntrain: {len(train)} imagenes '
          f'(DDR {len(all_names["ddr"].get("train", []))}, '
          f'IDRiD {len(all_names["idrid"].get("train", []))})')

    test = []
    for ds in ('ddr', 'idrid'):
        for n in all_names[ds].get('test', []):
            test.append({'image': n, 'dataset': ds})
    pd.DataFrame(test).to_csv(os.path.join(ROOT, 'data/splits/seg_fullres_test.csv'), index=False)
    print(f'test: {len(test)} imagenes '
          f'(DDR {len(all_names["ddr"].get("test", []))}, '
          f'IDRiD {len(all_names["idrid"].get("test", []))})')
    print(f'-> {OUT}')


if __name__ == '__main__':
    main()
