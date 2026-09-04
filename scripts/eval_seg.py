"""Evaluacion de segmentacion de lesiones (Dice / IoU) sobre ground truth real.

Usa el modelo multi-tarea (DAT + FPN) y compara contra el ground truth de
lesiones (IDRiD y DDR). Tambien puede evaluar el baseline sin entrenar:
Deform-CAM + umbral (pseudo-mascara directa).

Uso:
    python scripts/eval_seg.py --checkpoint checkpoints/dat_tiny_multitask/best.pt \
        --csv data/splits/idrid_seg.csv --img-dir data/processed/idrid_512 \
        --mask-dir data/processed/idrid_masks_512/ALL \
        --out checkpoints/dat_tiny_multitask/seg_idrid.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.transforms import get_val_transforms
from src.models.multitask import DATMultiTask


def dice_iou(pred: np.ndarray, gt: np.ndarray):
    inter = (pred & gt).sum()
    denom = pred.sum() + gt.sum()
    dice = (2 * inter) / (denom + 1e-8) if denom > 0 else 0.0
    union = (pred | gt).sum()
    iou = inter / (union + 1e-8) if union > 0 else 0.0
    return dice, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--mask-dir', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--image-col', default='image')
    ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--baseline', action='store_true',
                    help='evaluar pseudo-mascara Deform-CAM (sin FPN)')
    args = ap.parse_args()

    if args.baseline:
        from src.models import build_model
        from src.xai.deform_cam import DeformCAM
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        cfg = ckpt['config']
        cfg['model']['img_size'] = 512
        model = build_model({**cfg['model'], 'pretrained': None})
        model.load_state_dict(ckpt['model'])
        model.cuda().eval()
        dc = DeformCAM(model, grid_size=128)
    else:
        mt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        # joint_real guarda model.cls_checkpoint, multitask guarda multitask.cls_checkpoint
        try:
            cls_ckpt = mt['config']['multitask']['cls_checkpoint']
        except KeyError:
            cls_ckpt = mt['config']['model']['cls_checkpoint']
        model = DATMultiTask(cls_checkpoint=cls_ckpt)
        model.load_state_dict(mt['model'])
        model.cuda().eval()

    tf = get_val_transforms(512)
    df = pd.read_csv(args.csv)
    df = df.rename(columns={args.image_col: 'image'})

    dices, ious = [], []
    per_image = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc='eval seg'):
        name = str(row['image'])
        name = name[:-4] if name.lower().endswith(('.png', '.jpg', '.jpeg', '.tif')) else name
        img = cv2.imread(os.path.join(args.img_dir, f'{name}.jpg'))
        if img is None:
            continue
        x = tf(image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))['image'].unsqueeze(0).cuda()
        with torch.no_grad():
            if args.baseline:
                maps, _ = dc.heatmaps(x)
                seg_map = maps['density_cam'][0].cpu().numpy()
            else:
                _, seg = model(x, return_seg=True)
                seg_map = torch.sigmoid(seg[0, 0]).cpu().numpy()

        gt = cv2.imread(os.path.join(args.mask_dir, f'{name}.png'), 0) > 0
        pred = seg_map > args.thr
        if not gt.any():
            continue  # sin lesion real: no aporta al Dice medio
        d, i = dice_iou(pred, gt)
        dices.append(d)
        ious.append(i)
        per_image.append({'image': name, 'dice': float(d), 'iou': float(i),
                          'gt_frac': float(gt.mean()), 'pred_frac': float(pred.mean())})

    res = {'n': len(dices), 'dice_mean': float(np.mean(dices)) if dices else 0.0,
           'iou_mean': float(np.mean(ious)) if ious else 0.0,
           'per_image': per_image,
           'baseline': args.baseline}
    print(f'imagenes con lesion: {len(dices)}')
    print(f'Dice medio: {res["dice_mean"]:.4f} | IoU medio: {res["iou_mean"]:.4f}')

    out = args.out or (os.path.join(os.path.dirname(args.checkpoint),
                                    'seg_' + ('baseline' if args.baseline else 'fpn') + '.json'))
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)
    print(f'guardado en {out}')


if __name__ == '__main__':
    main()
