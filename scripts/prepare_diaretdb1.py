"""Integrar DIARETDB1 v2.1 a seg_fullres (train + val externa, test fijo intacto).

DIARETDB1 (Kauppi et al., BMVC 2007): 89 imagenes 1500x1152 + XMLs por experto
(_01.._04) con regiones circulares/poligonales, confianza High/Medium/Low y
tipo (Haemorrhages, Hard_exudates, Red_small_dots, Soft_exudates, ...).
Fusion pragmatica (~ protocolo oficial confGT=0.75): union de regiones con
confianza High de los 4 expertos.

Mapeo: Red_small_dots->MA(0), Haemorrhages->HE(1), Hard_exudates->EX(2),
Soft_exudates->SE(3). Disc/Fundus_area/IRMA/Neovascularisation->ignorados.
NOTA: las regiones son circulos/poligonos aproximados (no bordes exactos):
calidad train-only, como Retinal-Lesions.

Split propio del dataset (28 train / 61 test) -> seg_fullres/diaretdb1/{train,
test}; test = val externa, NO entra al CSV de test fijo.

Fuente: Kaggle nguyenhung1903/diaretdb1-v21 (sitio LUT original caido).
Cita: Kauppi et al., DIARETDB1 diabetic retinopathy database and evaluation
protocol, BMVC 2007.

Uso: python scripts/prepare_diaretdb1.py
"""
import os
import sys
import xml.etree.ElementTree as ET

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
SRC = os.path.join(ROOT, 'data/diaretdb1/ddb1_v02_01')
OUT = os.path.join(ROOT, 'data/processed/seg_fullres/diaretdb1')
TRAIN_CSV = os.path.join(ROOT, 'data/splits/seg_fullres_train.csv')

TYPE2CH = {
    'Red_small_dots': 0,
    'Haemorrhages': 1,
    'Hard_exudates': 2,
    'Soft_exudates': 3,
}


def _parse_coords(text):
    x, y = text.strip().split(',')
    return int(float(x)), int(float(y))


def rasterize(xml_path, shape):
    """Union de regiones High -> (4,H,W) uint8."""
    H, W = shape
    masks = np.zeros((4, H, W), 'uint8')
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return masks
    for marking in root.iter('marking'):
        conf = marking.findtext('confidencelevel')
        mtype = marking.findtext('markingtype')
        if conf != 'High' or mtype not in TYPE2CH:
            continue
        ch = TYPE2CH[mtype]
        layer = np.zeros((H, W), 'uint8')
        circ = marking.find('circleregion')
        poly = marking.find('polygonregion')
        if circ is not None:
            cx, cy = _parse_coords(circ.find('centroid/coords2d').text)
            rx_el = circ.find('radius[@direction="x"]')
            ry_el = circ.find('radius[@direction="y"]')
            rx = int(float(rx_el.text)) if rx_el is not None else 0
            ry = int(float(ry_el.text)) if ry_el is not None else rx
            cv2.ellipse(layer, (cx, cy), (max(rx, 1), max(ry, 1)), 0, 0, 360, 1, -1)
        elif poly is not None:
            pts = [_parse_coords(c.text) for c in poly.findall('coords2d')]
            if len(pts) >= 3:
                cv2.fillPoly(layer, [np.array(pts, 'int32')], 1)
        masks[ch] = np.maximum(masks[ch], layer)
    return masks


def split_names():
    out = {}
    for split, fn in (('train', 'ddb1_v02_01_train.txt'), ('test', 'ddb1_v02_01_test.txt')):
        names = []
        with open(os.path.join(SRC, fn)) as f:
            for line in f:
                parts = line.split()
                if parts:
                    names.append(os.path.splitext(os.path.basename(parts[0]))[0])
        out[split] = sorted(set(names))
    return out


def main():
    splits = split_names()
    print({k: len(v) for k, v in splits.items()})
    done = {}
    for split, names in splits.items():
        done[split] = []
        for name in tqdm(names, desc=f'diaretdb1/{split}'):
            img_path = os.path.join(SRC, 'images', name + '.png')
            img = cv2.imread(img_path)
            if img is None:
                continue
            raw_h, raw_w = img.shape[:2]
            _, (x0, y0, x1, y1) = crop_black_borders(img)
            union = np.zeros((4, raw_h, raw_w), 'uint8')
            for e in ('01', '02', '03', '04'):
                xp = os.path.join(SRC, 'groundtruth', f'{name}_{e}.xml')
                if os.path.exists(xp):
                    union = np.maximum(union, rasterize(xp, (raw_h, raw_w)))
            ys, xs = np.where(union.any(axis=0))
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
            for ch in range(4):
                mc = union[ch, y0:y1, x0:x1]
                if mc.shape != (Hc, Wc):
                    mc = cv2.resize(mc, (Wc, Hc), interpolation=cv2.INTER_NEAREST)
                arr[ch] = mc
            out_mask = os.path.join(OUT, split, 'masks', f'{name}.npy')
            os.makedirs(os.path.dirname(out_mask), exist_ok=True)
            np.save(out_mask, arr)
            done[split].append(name)
        print(f'{split}: {len(done[split])} ok')

    df = pd.read_csv(TRAIN_CSV)
    have = set(df[df['dataset'] == 'diaretdb1']['image'])
    new = [{'image': n, 'dataset': 'diaretdb1'} for n in done['train'] if n not in have]
    if new:
        df = pd.concat([df, pd.DataFrame(new)], ignore_index=True)
        df.to_csv(TRAIN_CSV, index=False)
    print(f'CSV train: {len(df)} filas (diaretdb1 nuevas: {len(new)})')


if __name__ == '__main__':
    main()
