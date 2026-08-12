"""Generacion de pseudo-mascaras debilmente supervisadas para EyePACS.

Pipeline (propuesta, Fase 3):
  1. Deform-CAM `density_cam` sobre cada imagen (batch en GPU) -> heatmap 0-1
  2. Suavizado gaussiano + umbral por percentil (top ~1% de píxeles) + morfologia
  3. Imagenes predichas como sanas (clase 0) -> sin archivo de mascara (cero)

NOTA (hallazgo): el CRF denso (pydensecrf) degrada estos heatmaps: la energia
pairwise aplana unarios extremadamente dispersos (frac >0.5 ~ 0.03%). Queda
disponible como flag opcional --crf para registro; por defecto se usa umbral
por percentil.

Salida: data/pseudomasks/eyepacs_512/<image>.png (0/255) + manifest CSV
con image, level, pred, lesion_frac.

Uso:
    python scripts/generate_pseudo_masks.py --checkpoint checkpoints/dat_tiny_512/best.pt \
        --csv data/splits/eyepacs_train.csv --img-dir data/processed/eyepacs_512 \
        --out data/pseudomasks/eyepacs_512
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from multiprocessing import Pool
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.transforms import get_val_transforms
from src.models import build_model
from src.xai.deform_cam import DeformCAM

MIN_FRAC, MAX_FRAC = 0.001, 0.60
PERCENTILE = 99.0          # fraccion objetivo ~1% de la imagen
BLUR_SIGMA = 12.0


def crf_refine(image_rgb, heatmap, iterations=5, sxy=(4, 4), srgb=(13, 13, 13),
               compat_gaussian=1, compat_bilateral=2):
    """CRF denso opcional (hallazgo: degrada unarios dispersos)."""
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax

    H, W = heatmap.shape
    prob = np.stack([1.0 - heatmap, heatmap], axis=0).astype('float32')
    d = dcrf.DenseCRF2D(W, H, 2)
    d.setUnaryEnergy(unary_from_softmax(prob))
    d.addPairwiseGaussian(sxy=sxy, compat=compat_gaussian,
                          kernel=dcrf.DIAG_KERNEL,
                          normalization=dcrf.NORMALIZE_SYMMETRIC)
    d.addPairwiseBilateral(sxy=sxy, srgb=srgb, rgbim=image_rgb,
                           compat=compat_bilateral,
                           kernel=dcrf.DIAG_KERNEL,
                           normalization=dcrf.NORMALIZE_SYMMETRIC)
    Q = d.inference(iterations)
    return np.array(Q).reshape(2, H, W)[1]


def heatmap_to_mask(heatmap, use_crf=False, image_rgb=None):
    """Suaviza + umbral por percentil + morfologia. Devuelve (mask, frac)."""
    h = cv2.GaussianBlur(heatmap, (0, 0), BLUR_SIGMA)
    if use_crf and image_rgb is not None:
        h = crf_refine(image_rgb, h)
    thr = np.percentile(h, PERCENTILE)
    mask = (h >= thr).astype('uint8')
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask, float(mask.mean())


def process_batch(batch, model, dc, tf, out_dir, use_crf):
    """batch: lista de dicts name/level/img_dir. Devuelve filas del manifest."""
    if not batch:
        return []
    imgs = []
    for item in batch:
        img_bgr = cv2.imread(os.path.join(item['img_dir'], item['name'] + '.jpg'))
        item['img'] = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        imgs.append(tf(image=item['img'])['image'])
    x = torch.stack(imgs).cuda()

    maps, preds = dc.heatmaps(x)
    heatmaps = maps['density_cam'].cpu().numpy()  # [B, 512, 512] en [0,1]

    if use_crf:
        with Pool(4) as pool:
            refined = pool.starmap(crf_refine, zip([b['img'] for b in batch],
                                                   [h for h in heatmaps]))
    else:
        refined = heatmaps

    rows = []
    for item, heat, pred in zip(batch, refined, preds.tolist()):
        mask, frac = heatmap_to_mask(heat, use_crf=False, image_rgb=item['img'])
        if pred == 0 or frac < MIN_FRAC or frac > MAX_FRAC:
            frac, mask = 0.0, np.zeros_like(mask)
        if frac >= MIN_FRAC:
            os.makedirs(out_dir, exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, item['name'] + '.png'), mask * 255)
        rows.append({'image': item['name'], 'level': item['level'],
                     'pred': pred, 'lesion_frac': float(frac)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--num-images', type=int, default=0, help='0 = todos')
    ap.add_argument('--n-healthy', type=int, default=4000, help='muestra de sanas')
    ap.add_argument('--crf', action='store_true', help='CRF opcional (degrada)')
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    cfg['model']['img_size'] = 512
    model = build_model({**cfg['model'], 'pretrained': None})
    model.load_state_dict(ckpt['model'])
    model.cuda().eval()
    dc = DeformCAM(model, grid_size=128)
    tf = get_val_transforms(512)

    df = pd.read_csv(args.csv)
    os.makedirs(args.out, exist_ok=True)
    diseased = df[df['level'] >= 1]
    healthy = df[df['level'] == 0].sample(
        n=min(args.n_healthy, (df['level'] == 0).sum()), random_state=42)
    sel = pd.concat([diseased, healthy]).reset_index(drop=True)
    if args.num_images:
        sel = sel.head(args.num_images)
    print(f'generando pseudo-mascaras para {len(sel)} imagenes '
          f'({len(diseased)} con RD, {len(healthy)} sanas)')

    items = [{'name': row['image'], 'level': row['level'], 'img_dir': args.img_dir}
             for _, row in sel.iterrows()]
    rows = []
    for i in tqdm(range(0, len(items), args.batch_size), desc='pseudo-mascaras'):
        rows += process_batch(items[i:i + args.batch_size], model, dc, tf,
                              args.out, args.crf)
        torch.cuda.empty_cache()

    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.manifest or os.path.join(args.out, 'manifest.csv'), index=False)
    with_mask = manifest[manifest['lesion_frac'] >= MIN_FRAC]
    print(f'\n{len(with_mask)} mascaras con lesion / {len(sel)} procesadas -> {args.out}')
    print('dist pred:', manifest['pred'].value_counts().sort_index().tolist())


if __name__ == '__main__':
    main()
