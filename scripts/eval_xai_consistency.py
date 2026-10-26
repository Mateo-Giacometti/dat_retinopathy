"""X3 — consistencia entre Deform-CAM y el segmentador EffNet.

Corre el segmentador full-res (sliding window), guarda la máscara predicha y
compara el top-k de Deform-CAM con la máscara predicha y con la GT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_segmenter import sliding_window_predict  # noqa: E402
from eval_xai_faithfulness import load_records  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402
from src.xai.faithfulness import (  # noqa: E402
    bootstrap_ci,
    dice_iou,
    energy_pointing_game,
    topk_mask,
)


def load_gt_512(ds, name):
    root = ROOT / ('data/processed/idrid_masks_512' if ds == 'idrid'
                   else 'data/processed/ddr_masks_512')
    p = root / 'ALL' / f'{name}.png'
    if not p.exists():
        return None
    m = cv2.imread(str(p), 0)
    return (m > 0) if m is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seg-checkpoint', default='checkpoints/seg_abl_A2/best.pt')
    ap.add_argument('--maps', default='checkpoints/dat_tiny_512/xai_v2/maps')
    ap.add_argument('--out', default='checkpoints/dat_tiny_512/xai_v2/x3_consistency_report.json')
    ap.add_argument('--pred-dir', default='checkpoints/dat_tiny_512/xai_v2/x3_seg_pred')
    ap.add_argument('--datasets', default='idrid,ddr')
    ap.add_argument('--patch-size', type=int, default=256)
    ap.add_argument('--stride', type=int, default=128)
    ap.add_argument('--num-images', type=int, default=0)
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    ckpt_path = ROOT / args.seg_checkpoint if not Path(args.seg_checkpoint).is_absolute() \
        else Path(args.seg_checkpoint)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    model = Segmenter(
        encoder=cfg['model']['encoder'],
        n_classes=cfg['model'].get('n_classes', 5),
        fpn_channels=cfg['model'].get('fpn_channels', 128),
        decoder=cfg['model'].get('decoder', 'fpn'),
    ).to(args.device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    records = []
    for ds in args.datasets.split(','):
        records.extend(load_records(ds.strip(), args.num_images))
    maps_root = ROOT / args.maps
    pred_root = ROOT / args.pred_dir
    seg_root = ROOT / 'data/processed/seg_fullres'
    rows = []
    for rec in tqdm(records, desc='X3 consistency'):
        ds, name = rec['dataset'], rec['name']
        img_path = seg_root / ds / 'test' / 'images' / f'{name}.jpg'
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        probs = sliding_window_predict(model, img, args.patch_size, args.stride,
                                       args.device, tta=False)
        pred = probs.argmax(0).astype('uint8')
        pred = cv2.resize(pred, (512, 512), interpolation=cv2.INTER_NEAREST)
        out_p = pred_root / ds / f'{name}.npy'
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_p, pred)
        pm = pred > 0
        gt = load_gt_512(ds, name)
        mpath = maps_root / ds / 'density_cam' / f'{name}.npy'
        if not mpath.exists():
            continue
        m = np.load(mpath)
        top = topk_mask(m, 10)
        d_pred, i_pred = dice_iou(top, pm)
        e_pred = energy_pointing_game(m, pm)
        row = {'dataset': ds, 'name': name, 'level': rec['level'],
               'dice_top10_pred': d_pred, 'iou_top10_pred': i_pred,
               'energy_pred': e_pred,
               'pred_fraction': float(pm.mean()),
               'cam_fraction': float(top.mean())}
        if gt is not None and gt.shape == pm.shape:
            d_gt, i_gt = dice_iou(top, gt)
            row.update({'dice_top10_gt': d_gt, 'iou_top10_gt': i_gt,
                        'energy_gt': energy_pointing_game(m, gt)})
            d_pred_gt, _ = dice_iou(pm, gt)
            row['dice_seg_gt'] = d_pred_gt
        rows.append(row)

    summary = {}
    for ds in sorted({r['dataset'] for r in rows}):
        sub = [r for r in rows if r['dataset'] == ds]
        summary[ds] = {}
        for metric in ('dice_top10_pred', 'iou_top10_pred', 'energy_pred',
                       'dice_top10_gt', 'energy_gt', 'dice_seg_gt'):
            vals = [r.get(metric, np.nan) for r in sub]
            summary[ds][metric] = bootstrap_ci(vals, n_boot=args.bootstrap)
        summary[ds]['n'] = len(sub)

    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'meta': {'seg_checkpoint': args.seg_checkpoint,
                                        'patch_size': args.patch_size,
                                        'stride': args.stride},
                                'summary': summary, 'per_image': rows}, indent=2))
    print(f'reporte -> {out}')
    for ds, s in summary.items():
        print(ds, {k: round(v['mean'], 4) if isinstance(v, dict) else v
                   for k, v in s.items()})


if __name__ == '__main__':
    main()
