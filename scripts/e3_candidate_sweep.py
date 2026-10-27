"""Barrido de umbral de candidatos usando el cache MA de validación."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from ma_candidates import candidate_stats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default='checkpoints/ma_stage2/cache/val')
    ap.add_argument('--thresholds',
                    default='0.00000001,0.0000001,0.000001,0.00001,0.0001,0.001')
    ap.add_argument('--out',
                    default='checkpoints/ma_stage2/e3_0_candidate_sweep.json')
    args = ap.parse_args()
    taus = [float(x) for x in args.thresholds.split(',')]
    files = sorted(Path(ROOT / args.cache_dir).glob('*.npz'))
    rows = []
    for f in tqdm(files, desc='sweep'):
        z = np.load(f)
        ma = z['ma'].astype('float32')
        gt = z['gt'] > 0
        ds = f.name.split('__')[0]
        row = {'dataset': ds, 'name': f.stem, 'by_threshold': {}}
        for t in taus:
            row['by_threshold'][str(t)] = candidate_stats(ma, t, gt)
        rows.append(row)
    out = {'thresholds': taus, 'n_images': len(rows), 'per_image': rows}
    summary = {}
    for t in taus:
        vals = [r['by_threshold'][str(t)] for r in rows]
        gt = sum(v['n_gt'] for v in vals)
        cov = sum(v['covered_lesions'] for v in vals)
        rec = [v['candidate_recall'] for v in vals if np.isfinite(v['candidate_recall'])]
        pre = [v['candidate_precision'] for v in vals if np.isfinite(v['candidate_precision'])]
        summary[str(t)] = {
            'n_gt': int(gt), 'covered': int(cov),
            'recall_micro': float(cov / max(gt, 1)),
            'recall_image_mean': float(np.mean(rec)) if rec else None,
            'precision_image_mean': float(np.mean(pre)) if pre else None,
            'candidates_per_image': float(np.mean([v['candidates_per_image'] for v in vals])),
        }
    out['summary'] = summary
    Path(ROOT / args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
