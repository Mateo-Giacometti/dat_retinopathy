"""E3.0 — diagnóstico de candidatos MA sobre el segmentador base.

Corre HR-FPN 512 sobre un split, extrae componentes MA a varios umbrales y
calcula candidate recall/precision vs las máscaras MA GT.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_segmenter import sliding_window_predict_scales  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    model = Segmenter(
        encoder=cfg['model']['encoder'],
        n_classes=cfg['model'].get('n_classes', 5),
        fpn_channels=cfg['model'].get('fpn_channels', 128),
        decoder=cfg['model'].get('decoder', 'fpn'),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, cfg


def val_records(datasets, max_images=0):
    df = pd.read_csv(ROOT / 'data/splits/seg_fullres_val.csv')
    df = df[df['dataset'].isin(datasets)]
    recs = []
    for _, r in df.iterrows():
        ds, name = r['dataset'], r['image']
        img = ROOT / f'data/processed/seg_fullres/{ds}/train/images/{name}.jpg'
        mask = ROOT / f'data/processed/seg_fullres/{ds}/train/masks/{name}.npy'
        if img.exists() and mask.exists():
            recs.append({'dataset': ds, 'name': name, 'img': img, 'mask': mask})
    if max_images:
        recs = recs[:max_images]
    return recs


def components(mask, min_area=1):
    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        mask.astype('uint8'), connectivity=8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h = [int(v) for v in stats[i, :4]]
        out.append({'label': i, 'area': area, 'bbox': (x, y, w, h),
                    'centroid': (float(cents[i][0]), float(cents[i][1]))})
    return labels, out


def gt_lesions(mask):
    _, comps = components(mask, min_area=1)
    return comps


def candidate_stats(ma_prob, thr, gt_ma):
    labels, comps = components(ma_prob >= thr, min_area=1)
    gt = gt_lesions(gt_ma)
    covered = 0
    for g in gt:
        x, y, w, h = g['bbox']
        sub = labels[y:y + h, x:x + w]
        # solapamiento con el componente GT (aproximado por bbox)
        gt_sub = gt_ma[y:y + h, x:x + w] > 0
        if np.any((sub > 0) & gt_sub):
            covered += 1
    positives = 0
    for c in comps:
        x, y, w, h = c['bbox']
        sub = labels[y:y + h, x:x + w] == c['label']
        gt_sub = gt_ma[y:y + h, x:x + w] > 0
        if np.any(sub & gt_sub):
            positives += 1
    return {
        'n_gt': len(gt),
        'n_candidates': len(comps),
        'candidate_recall': covered / len(gt) if gt else float('nan'),
        'candidate_precision': positives / len(comps) if comps else float('nan'),
        'candidates_per_image': len(comps),
        'covered_lesions': covered,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/seg_hrfpn_512/best.pt')
    ap.add_argument('--datasets', default='ddr,idrid,tjdr_uwf')
    ap.add_argument('--split', default='val', choices=['val'])
    ap.add_argument('--patch-size', type=int, default=512)
    ap.add_argument('--stride', type=int, default=128)
    ap.add_argument('--tta', action='store_true')
    ap.add_argument('--thresholds', default='0.01,0.02,0.05,0.1')
    ap.add_argument('--max-images', type=int, default=0)
    ap.add_argument('--out', default='checkpoints/ma_stage2/e3_0_candidates_val.json')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    model, cfg = load_model(ROOT / args.checkpoint, args.device)
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    records = val_records(datasets, args.max_images)
    thresholds = [float(x) for x in args.thresholds.split(',') if x.strip()]
    per_thr = {t: [] for t in thresholds}
    rows = []
    for rec in tqdm(records, desc='E3 candidates'):
        img = cv2.imread(str(rec['img']))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        probs = sliding_window_predict_scales(
            model, img, args.patch_size, args.stride, args.device,
            tta=args.tta, scales=None)
        H, W = probs.shape[1], probs.shape[2]
        gt = np.load(rec['mask'])[0]
        if gt.shape != (H, W):
            gt = cv2.resize(gt.astype('uint8'), (W, H),
                            interpolation=cv2.INTER_NEAREST)
        gt = gt > 0
        ma = probs[1]
        row = {'dataset': rec['dataset'], 'name': rec['name'],
               'by_threshold': {}}
        for t in thresholds:
            s = candidate_stats(ma, t, gt)
            s['threshold'] = t
            row['by_threshold'][str(t)] = s
            per_thr[t].append(s)
        rows.append(row)

    summary = {}
    for ds in datasets:
        sub = [r for r in rows if r['dataset'] == ds]
        summary[ds] = {}
        for t in thresholds:
            vals = [r['by_threshold'][str(t)] for r in sub]
            summary[ds][str(t)] = {
                'n_images': len(vals),
                'n_gt': int(sum(v['n_gt'] for v in vals)),
                'candidate_recall': float(np.mean([v['candidate_recall']
                                                   for v in vals])),
                'candidate_precision': float(np.mean([v['candidate_precision']
                                                      for v in vals])),
                'candidates_per_image': float(np.mean(
                    [v['candidates_per_image'] for v in vals])),
            }
    all_summary = {}
    for t in thresholds:
        vals = [r['by_threshold'][str(t)] for r in rows]
        all_summary[str(t)] = {
            'n_images': len(vals),
            'n_gt': int(sum(v['n_gt'] for v in vals)),
            'candidate_recall': float(np.mean([v['candidate_recall']
                                               for v in vals])),
            'candidate_precision': float(np.mean([v['candidate_precision']
                                                  for v in vals])),
            'candidates_per_image': float(np.mean(
                [v['candidates_per_image'] for v in vals])),
        }

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        'meta': {'checkpoint': args.checkpoint, 'datasets': datasets,
                 'split': 'val', 'patch_size': args.patch_size,
                 'stride': args.stride, 'tta': args.tta},
        'summary': all_summary, 'per_dataset': summary,
        'per_image': rows,
    }, indent=2))
    print(f'reporte -> {out}')
    for t in thresholds:
        s = all_summary[str(t)]
        print(f"thr={t:.2f} recall={s['candidate_recall']:.3f} "
              f"precision={s['candidate_precision']:.3f} "
              f"cand/img={s['candidates_per_image']:.1f} gt={s['n_gt']}")


if __name__ == '__main__':
    main()
