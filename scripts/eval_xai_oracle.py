"""X0-bis oracle: mapas con target=grado verdadero y comparación con target=predicho.

Genera mapas en `maps_gt/{dataset}/{method}/{name}.npy` y calcula localización
(PG/EPG/Dice@10/Coverage@10) para IDRiD y DDR. No calcula fidelidad.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_xai_faithfulness import (  # noqa: E402
    load_image_mask,
    load_model,
    load_records,
    map_path,
    save_map,
    to_tensor,
)
from src.xai.deform_cam import DeformCAM  # noqa: E402
from src.xai.faithfulness import (  # noqa: E402
    bootstrap_ci,
    dice_iou,
    energy_pointing_game,
    lesion_coverage,
    paired_bootstrap_diff,
    pointing_game,
    topk_mask,
)
from src.xai.gradcam import (  # noqa: E402
    gradcam_plus_plus,
    hirescam,
    integrated_gradients,
)

METHODS = ['density', 'density_cam', 'gradcam++', 'hirescam', 'ig']
SUBSETS = {
    'all': lambda r: True,
    'rd_ge_1': lambda r: r['level'] is not None and r['level'] >= 1,
    'correct': lambda r: r['correct'],
}


def map_for_target(model, img, method, target, device, ig_steps=25):
    x = to_tensor(img, device)
    if method in ('density', 'density_cam'):
        cam = DeformCAM(model)
        maps, _ = cam.heatmaps(x, target_class=target)
        return maps[method][0].cpu().numpy()
    if method == 'gradcam++':
        m, _ = gradcam_plus_plus(model, x, target_class=target)
        return m.numpy()
    if method == 'hirescam':
        m, _ = hirescam(model, x, target_class=target)
        return m.numpy()
    if method == 'ig':
        m, _ = integrated_gradients(model, x, target_class=target,
                                    steps=ig_steps)
        return m.numpy()
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/dat_tiny_512/best.pt')
    ap.add_argument('--out', default='checkpoints/dat_tiny_512/xai_v2')
    ap.add_argument('--x0-report',
                    default='checkpoints/dat_tiny_512/xai_v2/x0_report.json')
    ap.add_argument('--datasets', default='idrid,ddr')
    ap.add_argument('--methods', default='density,density_cam,gradcam++,hirescam,ig')
    ap.add_argument('--ig-steps', type=int, default=25)
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--num-images', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    records = []
    for ds in datasets:
        records.extend(load_records(ds, args.num_images))
    records = [r for r in records if r['level'] is not None]
    model, _, _ = load_model(str(ROOT / args.checkpoint), args.device)
    x0_path = ROOT / args.x0_report if not Path(args.x0_report).is_absolute() \
        else Path(args.x0_report)
    x0 = json.load(open(x0_path))
    t0 = time.time()

    per_image = []
    for rec in tqdm(records, desc='oracle maps'):
        img, mask, per = load_image_mask(rec)
        pred_row = x0['per_image'].get(
            f"{rec['dataset']}/density_cam/{rec['name']}")
        pred = int(pred_row['pred']) if pred_row else None
        correct = bool(pred == rec['level']) if pred is not None else False
        row = {'dataset': rec['dataset'], 'name': rec['name'],
               'level': int(rec['level']), 'pred': pred, 'correct': correct,
               'methods': {}}
        for method in methods:
            p = out / 'maps_gt' / rec['dataset'] / method / f"{rec['name']}.npy"
            if args.overwrite or not p.exists():
                m = map_for_target(model, img, method, int(rec['level']),
                                   args.device, args.ig_steps)
                save_map(p, m)
            else:
                m = np.load(p)
            row['methods'][method] = {
                'pg': pointing_game(m, mask),
                'epg': energy_pointing_game(m, mask),
                'dice@10': dice_iou(topk_mask(m, 10), mask)[0],
                'coverage@10': lesion_coverage(m, mask, 10)['coverage'],
            }
        per_image.append(row)
    print(f'mapas GT listos en {time.time()-t0:.1f}s')

    summary = {}
    for ds in datasets:
        for subset, fn in SUBSETS.items():
            rows = [r for r in per_image if r['dataset'] == ds and fn(r)]
            summary.setdefault(ds, {}).setdefault(subset, {})
            for method in methods:
                summary[ds][subset][method] = {}
                for metric in ('pg', 'epg', 'dice@10', 'coverage@10'):
                    vals = [r['methods'][method][metric] for r in rows]
                    summary[ds][subset][method][metric] = bootstrap_ci(
                        vals, n_boot=args.bootstrap, seed=args.seed)

    comparisons = {}
    for ds in datasets:
        for subset, fn in SUBSETS.items():
            rows = [r for r in per_image if r['dataset'] == ds and fn(r)]
            comparisons.setdefault(ds, {}).setdefault(subset, {})
            for method in methods:
                if method == 'density':
                    continue
                gt = [r['methods'][method]['pg'] for r in rows]
                pr = []
                for r in rows:
                    key = f"{ds}/{method}/{r['name']}"
                    pr.append(x0['per_image'].get(key, {}).get('pg', np.nan))
                comparisons[ds][subset][method] = {
                    'pg': paired_bootstrap_diff(gt, pr, n_boot=args.bootstrap,
                                                seed=args.seed),
                }
                gt = [r['methods'][method]['epg'] for r in rows]
                pr = [x0['per_image'].get(f"{ds}/{method}/{r['name']}", {})
                      .get('epg', np.nan) for r in rows]
                comparisons[ds][subset][method]['epg'] = \
                    paired_bootstrap_diff(gt, pr, n_boot=args.bootstrap,
                                          seed=args.seed)

    report = {
        'meta': {
            'checkpoint': args.checkpoint,
            'datasets': datasets,
            'methods': methods,
            'n_records': len(records),
            'ig_steps': args.ig_steps,
            'bootstrap': args.bootstrap,
            'seed': args.seed,
            'target': 'grado verdadero',
            'pred_maps': 'x0_report.json (target=clase predicha)',
        },
        'summary': summary,
        'comparisons_gt_minus_pred': comparisons,
        'per_image': per_image,
    }
    (out / 'x0_gt_report.json').write_text(json.dumps(report, indent=2))
    print(f'reporte -> {out / "x0_gt_report.json"}')
    for ds in datasets:
        for subset in ('all', 'rd_ge_1', 'correct'):
            s = summary[ds][subset].get('density_cam', {})
            print(f"{ds}/{subset}: n={s.get('pg', {}).get('n', 0)} "
                  f"PG={s.get('pg', {}).get('mean', float('nan')):.3f} "
                  f"EPG={s.get('epg', {}).get('mean', float('nan')):.3f}")


if __name__ == '__main__':
    main()
