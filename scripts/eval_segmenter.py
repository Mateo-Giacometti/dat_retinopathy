"""Evaluacion sliding-window para segmentacion por parches.

Reconstruye el mapa full-res promediando ventanas solapadas y computa
Dice/IoU/AUPR por clase (MA, HE, EX, SE) y global (mDice).

Uso:
    python scripts/eval_segmenter.py --checkpoint checkpoints/seg_dat/best.pt \
        --split test --patch-size 256 --stride 128
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.segmenter import Segmenter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ['bg', 'MA', 'HE', 'EX', 'SE']


def sliding_window_predict(model, img, patch_size=256, stride=128, device='cuda',
                           tta=False):
    """Promedia predicciones softmax de ventanas solapadas. Retorna [C, H, W] probs.
    tta: promedia {orig, flipH, flipV, flipHV} por ventana (Ayhan et al. 2020)."""
    H, W = img.shape[:2]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    # acumular probs y conteos
    n_classes = 5
    accum = np.zeros((n_classes, H, W), dtype='float32')
    count = np.zeros((H, W), dtype='float32')

    ys = list(range(0, H - patch_size + 1, stride))
    xs = list(range(0, W - patch_size + 1, stride))
    if ys[-1] != H - patch_size:
        ys.append(H - patch_size)
    if xs[-1] != W - patch_size:
        xs.append(W - patch_size)

    model.eval()
    with torch.no_grad():
        for y0 in ys:
            for x0 in xs:
                patch = img[y0:y0 + patch_size, x0:x0 + patch_size]
                patch = (patch.astype('float32') / 255.0 - mean) / std
                x = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x)  # [1, 5, 256, 256]
                probs = F.softmax(logits.float(), dim=1)[0].cpu().numpy()
                if tta:
                    # flips H/V/HV: inferir flippeado y deshacer
                    acc = probs.copy()
                    for flip_d in ([2], [3], [2, 3]):
                        xf = torch.flip(x, dims=flip_d)
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            lf = model(xf)
                        pf = F.softmax(lf.float(), dim=1)[0].cpu().numpy()
                        acc += np.flip(pf, axis=tuple(d - 1 for d in flip_d))
                    probs = acc / 4.0
                accum[:, y0:y0 + patch_size, x0:x0 + patch_size] += probs
                count[y0:y0 + patch_size, x0:x0 + patch_size] += 1

    count = np.maximum(count, 1)
    return accum / count  # [C, H, W]


def sliding_window_predict_scales(model, img, patch_size=256, stride=128,
                                  device='cuda', tta=False, scales=None):
    """Promedia sliding-window sobre varias escalas de imagen."""
    if not scales:
        return sliding_window_predict(model, img, patch_size, stride, device,
                                      tta=tta)
    H, W = img.shape[:2]
    accum = None
    n = 0
    for s in scales:
        h, w = int(round(H * s)), int(round(W * s))
        if h < patch_size or w < patch_size:
            continue
        if abs(s - 1.0) < 1e-6:
            im = img
        else:
            im = cv2.resize(img, (w, h),
                            interpolation=cv2.INTER_AREA if s < 1.0
                            else cv2.INTER_LINEAR)
        p = sliding_window_predict(model, im, patch_size, stride, device,
                                   tta=tta)
        p = cv2.resize(p.transpose(1, 2, 0), (W, H),
                       interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
        accum = p if accum is None else accum + p
        n += 1
    if accum is None:
        return sliding_window_predict(model, img, patch_size, stride, device,
                                      tta=tta)
    return accum / n


def dice_iou_aupr(pred, gt, prob=None):
    """pred, gt: [H,W] bool. prob: [H,W] float para AUPR."""
    inter = (pred & gt).sum()
    dice = 2 * inter / (pred.sum() + gt.sum() + 1e-8) if (pred.sum() + gt.sum()) > 0 else (1.0 if not gt.any() and not pred.any() else 0.0)
    union = (pred | gt).sum()
    iou = inter / (union + 1e-8) if union > 0 else (1.0 if not gt.any() and not pred.any() else 0.0)
    aupr = 0.0
    if prob is not None and gt.any():
        from sklearn.metrics import average_precision_score
        try:
            aupr = average_precision_score(gt.ravel(), prob.ravel())
        except Exception:
            aupr = 0.0
    return dice, iou, aupr


def evaluate_sets(model, datasets, split, patch_size, stride, device, tta=False,
                  thresholds=None, scales=None, model2=None, patch_size2=384,
                  stride2=128, weights=None):
    """Evalua sliding-window sobre datasets dados. Devuelve dict de promedios."""
    results = {n: {'dice': [], 'iou': [], 'aupr': []} for n in NAMES[1:]}
    results['mean'] = {'dice': [], 'iou': [], 'aupr': []}

    # iterar imagenes full-res
    seg_root = os.path.join(ROOT, 'data/processed/seg_fullres')
    for ds in datasets:
        img_dir = os.path.join(seg_root, ds, split, 'images')
        mask_dir = os.path.join(seg_root, ds, split, 'masks')
        if not os.path.isdir(img_dir):
            continue
        for f in tqdm(sorted(os.listdir(img_dir)), desc=f'eval {ds}/{split}'):
            name = f[:-4]
            img = cv2.imread(os.path.join(img_dir, f))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            probs = sliding_window_predict_scales(model, img, patch_size, stride,
                                                  device, tta=tta, scales=scales)
            if model2 is not None:
                probs2 = sliding_window_predict_scales(
                    model2, img, patch_size2, stride2, device, tta=tta,
                    scales=scales)
                if probs2.shape != probs.shape:
                    probs2 = np.stack([
                        cv2.resize(probs2[c], (probs.shape[2], probs.shape[1]),
                                   interpolation=cv2.INTER_LINEAR)
                        for c in range(probs2.shape[0])
                    ])
                w = np.asarray(weights if weights is not None
                               else [0.5] * 5, dtype=np.float32)[:, None, None]
                probs = w * probs + (1.0 - w) * probs2
                probs = probs / np.maximum(probs.sum(0, keepdims=True), 1e-8)
            pred = probs.argmax(0)  # [H,W] 0..4
            if thresholds is not None:
                thr = np.array([0.0] + [thresholds[k] for k in NAMES[1:]],
                               dtype='float32')
                keep = probs.max(0) >= thr[pred]
                pred = pred.copy()
                pred[~keep] = 0

            gt_arr = np.load(os.path.join(mask_dir, f'{name}.npy'))  # (4, H, W)
            # gt_arr ya esta en el mismo crop que img (full-res), pero probs es
            # sobre el crop. Si H,W difieren por 1px de redondeo, hacer resize nearest
            if gt_arr.shape[1] != probs.shape[1] or gt_arr.shape[2] != probs.shape[2]:
                gt_resized = np.stack([
                    cv2.resize(gt_arr[c].astype('uint8'),
                               (probs.shape[2], probs.shape[1]),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
                    for c in range(4)
                ])
            else:
                gt_resized = gt_arr.astype(bool)

            for c, lesion in enumerate(NAMES[1:], start=1):
                gt_c = gt_resized[c - 1]
                pred_c = (pred == c)
                prob_c = probs[c]
                d, i, a = dice_iou_aupr(pred_c, gt_c, prob_c)
                results[lesion]['dice'].append(d)
                results[lesion]['iou'].append(i)
                results[lesion]['aupr'].append(a)
    return results


def summarize(results):
    # promedios
    for k in list(results.keys()):
        if k == 'mean':
            continue
        for m in ('dice', 'iou', 'aupr'):
            results['mean'][m].append(np.mean(results[k][m]))

    for lesion in NAMES[1:] + ['mean']:
        d = np.mean(results[lesion]['dice'])
        i = np.mean(results[lesion]['iou'])
        a = np.mean(results[lesion]['aupr'])
        print(f'{lesion:6s} | Dice {d:.4f} | IoU {i:.4f} | AUPR {a:.4f}')
    return {k: {m: float(np.mean(v[m])) for m in ('dice', 'iou', 'aupr')}
            for k, v in results.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--split', default='test', choices=['train', 'test', 'val'])
    ap.add_argument('--patch-size', type=int, default=256)
    ap.add_argument('--stride', type=int, default=128)
    ap.add_argument('--datasets', default=None,
                    help='lista coma-separada; default=test fijo de seg_fullres_test.csv. '
                         'Ej. maples,diaretdb1,tjdr,tjdr_uwf para val externa.')
    ap.add_argument('--tta', action='store_true',
                    help='test-time augmentation (flips H/V/HV promediados)')
    ap.add_argument('--thresholds', default=None,
                    help='JSON con thresholds por clase (tune_seg_thresholds.py)')
    ap.add_argument('--tta-scales', default=None,
                    help='escalas separadas por coma, ej. 0.75,1.0,1.25')
    ap.add_argument('--checkpoint2', default=None,
                    help='segundo checkpoint para ensemble')
    ap.add_argument('--patch-size2', type=int, default=384)
    ap.add_argument('--stride2', type=int, default=128)
    ap.add_argument('--weights', default='0.5,0.5,0.5,0.5,0.5',
                    help='pesos del modelo 1 por clase (bg,MA,HE,EX,SE)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    device = 'cuda'

    model = Segmenter(
        encoder=cfg['model']['encoder'],
        n_classes=cfg['model'].get('n_classes', 5),
        fpn_channels=cfg['model'].get('fpn_channels', 128),
        decoder=cfg['model'].get('decoder', 'fpn'),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    model2 = None
    if args.checkpoint2:
        ckpt2 = torch.load(args.checkpoint2, map_location='cpu',
                           weights_only=False)
        cfg2 = ckpt2['config']
        model2 = Segmenter(
            encoder=cfg2['model']['encoder'],
            n_classes=cfg2['model'].get('n_classes', 5),
            fpn_channels=cfg2['model'].get('fpn_channels', 128),
            decoder=cfg2['model'].get('decoder', 'fpn'),
        ).to(device)
        model2.load_state_dict(ckpt2['model'])
        model2.eval()
        print(f'ensemble con {args.checkpoint2}')

    if args.datasets:
        datasets = [d.strip() for d in args.datasets.split(',')]
    else:
        # test fijo: solo lo declarado en seg_fullres_test.csv (nunca mezcla externa)
        import pandas as pd
        _csv = os.path.join(ROOT, 'data/splits/seg_fullres_test.csv')
        datasets = sorted(pd.read_csv(_csv)['dataset'].unique().tolist())
    print(f'datasets a evaluar: {datasets}')
    scales = None
    if args.tta_scales:
        scales = [float(x) for x in args.tta_scales.split(',') if x.strip()]
    thresholds = None
    if args.thresholds:
        tp = Path(args.thresholds)
        if not tp.is_absolute():
            tp = ROOT / tp
        thresholds = json.load(open(tp))['thresholds']
        print(f'thresholds: {thresholds}')

    results = evaluate_sets(model, datasets, args.split,
                            args.patch_size, args.stride, device,
                            tta=args.tta, thresholds=thresholds,
                            scales=scales, model2=model2,
                            patch_size2=args.patch_size2,
                            stride2=args.stride2,
                            weights=[float(x) for x in args.weights.split(',')])
    summary = summarize(results)

    out = args.out or os.path.join(os.path.dirname(args.checkpoint),
                                   f'eval_{args.split}.json')
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'guardado en {out}')


if __name__ == '__main__':
    main()
