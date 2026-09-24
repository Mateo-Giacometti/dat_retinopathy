"""Integrar E-Ophtha a seg_fullres (solo train, test fijo intacto).

E-Ophtha (TeleOphta Consortium, ADCIS): fondo + mascara PNG por visita/paciente.
  - e_optha_MA/MA/{pac}/{img}.JPG + Annotation_MA/{pac}/{img}.png -> canal MA.
    NOTA ADCIS: el subset MA incluye microaneurismas Y pequenas hemorragias
    mezcladas en la misma mascara (se documenta, no se separan).
  - e_optha_EX/EX/{pac}/{img}.jpg + Annotation_EX/{pac}/{img}_EX.png -> canal EX.
  - healthy/ de ambos (sin mascara) -> mascara cero (negativos).

Formato de salida identico a prepare_seg_data.py:
  data/processed/seg_fullres/eophtha/train/images/{name}.jpg
  data/processed/seg_fullres/eophtha/train/masks/{name}.npy  (4,H,W) [MA,HE,EX,SE]
y append idempotente a data/splits/seg_fullres_train.csv (dataset='eophtha').

Cita obligatoria (licencia TeleOphta): "The databases e-ophtha EX, e-ophtha MA
and e-ophtha DR are provided free of charge by the partners of the TeleOphta
Consortium (http://cmm.ensmp.fr/Projects/TeleOphta/index.html)".
Ref: Decenciere et al., TeleOphta, IRBM 2013, doi:10.1016/j.irbm.2013.01.010.

Uso: python scripts/prepare_eophtha.py [--qc]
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
SRC = os.path.join(ROOT, 'data/eophtha')
OUT = os.path.join(ROOT, 'data/processed/seg_fullres/eophtha/train')
TRAIN_CSV = os.path.join(ROOT, 'data/splits/seg_fullres_train.csv')
TYPES = ['MA', 'HE', 'EX', 'SE']

SUBSETS = {
    # subset: (img_sub, mask_sub, mask_suffix, canal)
    'MA': ('e_optha_MA/MA', 'e_optha_MA/Annotation_MA', '', 0),
    'EX': ('e_optha_EX/EX', 'e_optha_EX/Annotation_EX', '_EX', 2),
}


def _find_img(img_dir, stem):
    for ext in ('.JPG', '.jpg', '.JPEG', '.jpeg', '.png'):
        p = os.path.join(img_dir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def collect_pairs():
    """Devuelve lista de (name, img_path, {canal: mask_path|None})."""
    pairs = []
    for subset, (img_sub, mask_sub, suf, ch) in SUBSETS.items():
        img_root = os.path.join(SRC, img_sub)
        mask_root = os.path.join(SRC, mask_sub)
        for pac in sorted(os.listdir(img_root)):
            pdir = os.path.join(img_root, pac)
            if not os.path.isdir(pdir):
                continue
            for f in sorted(os.listdir(pdir)):
                if not f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                stem = os.path.splitext(f)[0]
                mp = os.path.join(mask_root, pac, stem + suf + '.png')
                pairs.append((stem, os.path.join(pdir, f),
                              {ch: mp if os.path.exists(mp) else None}))
        # sanas (sin mascara)
        healthy_root = os.path.join(SRC, os.path.dirname(img_sub), 'healthy')
        if os.path.isdir(healthy_root):
            for entry in sorted(os.listdir(healthy_root)):
                pdir = os.path.join(healthy_root, entry)
                files = [pdir] if os.path.isfile(pdir) else [
                    os.path.join(pdir, f) for f in sorted(os.listdir(pdir))]
                for fp in files:
                    if not fp.lower().endswith(('.jpg', '.jpeg', '.png')):
                        continue
                    stem = os.path.splitext(os.path.basename(fp))[0]
                    pairs.append((f'H_{stem}', fp, {}))
    return pairs


def process_pair(name, img_path, ch_masks):
    img = cv2.imread(img_path)
    if img is None:
        return None
    raw_h, raw_w = img.shape[:2]
    _, (x0, y0, x1, y1) = crop_black_borders(img)
    # expandir box a lesiones fuera del circulo
    raw_masks = {}
    for ch, mp in ch_masks.items():
        if mp is None:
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
    out_img = os.path.join(OUT, 'images', f'{name}.jpg')
    os.makedirs(os.path.dirname(out_img), exist_ok=True)
    cv2.imwrite(out_img, img_c, [cv2.IMWRITE_JPEG_QUALITY, 90])

    Hc, Wc = img_c.shape[:2]
    arr = np.zeros((4, Hc, Wc), 'uint8')
    for ch, m in raw_masks.items():
        mc = m[y0:y1, x0:x1]
        if mc.shape[:2] != (Hc, Wc):
            mc = cv2.resize(mc, (Wc, Hc), interpolation=cv2.INTER_NEAREST)
        arr[ch] = (mc > 0).astype('uint8')
    out_mask = os.path.join(OUT, 'masks', f'{name}.npy')
    os.makedirs(os.path.dirname(out_mask), exist_ok=True)
    np.save(out_mask, arr)
    return {'frac': (arr > 0).mean(axis=(1, 2)).round(6).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qc', action='store_true', help='guardar overlays de control')
    args = ap.parse_args()

    pairs = collect_pairs()
    print(f'pares detectados: {len(pairs)}')
    # fusionar por nombre: la misma imagen puede estar en MA y EX (distinto canal)
    merged = {}
    for name, img_path, ch_masks in pairs:
        if name not in merged:
            merged[name] = [img_path, {}]
        merged[name][1].update(ch_masks)
    print(f'unicos tras fusion MA+EX: {len(merged)} (colisiones: {len(pairs) - len(merged)})')
    pairs = [(n, ip, cm) for n, (ip, cm) in merged.items()]
    stats = []
    done = []
    for name, img_path, ch_masks in tqdm(pairs, desc='eophtha'):
        r = process_pair(name, img_path, ch_masks)
        if r is None:
            print(f'  AVISO: no se pudo leer {img_path}')
            continue
        stats.append((name, ch_masks, r['frac']))
        done.append(name)

    # auditoria
    n_lesion = sum(1 for _, cm, f in stats if any(v > 0 for v in f))
    n_empty = len(stats) - n_lesion
    print(f'procesadas: {len(stats)} (con lesion: {n_lesion}, vacias: {n_empty})')

    # QC overlays: 1 MA + 1 EX con lesion
    if args.qc:
        qcdir = os.path.join(SRC, '_qc')
        os.makedirs(qcdir, exist_ok=True)
        shown = set()
        for name, cm, f in stats:
            ch = next(iter(cm)) if cm else None
            if ch is None or ch in shown or f[ch] == 0:
                continue
            img = cv2.imread(os.path.join(OUT, 'images', f'{name}.jpg'))
            m = np.load(os.path.join(OUT, 'masks', f'{name}.npy'))[ch] > 0
            ov = img.copy()
            ov[m] = (ov[m] * 0.4 + np.array([0, 0, 255]) * 0.6).astype('uint8')
            cv2.imwrite(os.path.join(qcdir, f'overlay_{name}.png'), ov)
            shown.add(ch)
            if len(shown) == 2:
                break
        print(f'overlays -> {qcdir}/')

    # append idempotente al CSV de train
    df = pd.read_csv(TRAIN_CSV) if os.path.exists(TRAIN_CSV) else pd.DataFrame(columns=['image', 'dataset'])
    have = set(df[df['dataset'] == 'eophtha']['image'])
    new = [{'image': n, 'dataset': 'eophtha'} for n in done if n not in have]
    if new:
        df = pd.concat([df, pd.DataFrame(new)], ignore_index=True)
        df.to_csv(TRAIN_CSV, index=False)
    print(f'CSV train: {len(df)} filas (eophtha nuevas: {len(new)}, existentes: {len(have)})')


if __name__ == '__main__':
    main()
