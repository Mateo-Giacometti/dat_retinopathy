"""X2 — perturbación causal de lesiones.

Borra/inpainta lesiones GT (ALL, MA, HE, EX, SE) y un control random, y mide
ΔP de la clase predicha y de P(referible). Correlaciona con Deform-CAM.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_xai_faithfulness import load_image_mask, load_model, load_records, to_tensor  # noqa: E402
from src.xai.faithfulness import bootstrap_ci, energy_pointing_game  # noqa: E402


def predict_probs(model, img, device):
    x = to_tensor(img, device)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16,
                                         enabled=device.startswith('cuda')):
        p = F.softmax(model(x).float(), dim=1)[0].cpu().numpy()
    return p


def inpaint(img, mask):
    u8 = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    m = (mask.astype(np.uint8) * 255)
    if m.sum() == 0:
        return img.copy()
    out = cv2.inpaint(u8, m, 3, cv2.INPAINT_TELEA)
    return out.astype(np.float32) / 255.0


def shifted_mask(mask, rng):
    H, W = mask.shape
    dy = int(rng.integers(-H // 4, H // 4 + 1))
    dx = int(rng.integers(-W // 4, W // 4 + 1))
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(mask.astype(np.uint8), M, (W, H),
                         flags=cv2.INTER_NEAREST, borderValue=0)
    return out.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/dat_tiny_512/best.pt')
    ap.add_argument('--maps', default='checkpoints/dat_tiny_512/xai_v2/maps')
    ap.add_argument('--out', default='checkpoints/dat_tiny_512/xai_v2/x2_causal_report.json')
    ap.add_argument('--datasets', default='idrid,ddr')
    ap.add_argument('--num-images', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    model, _, _ = load_model(str(ROOT / args.checkpoint), args.device)
    records = []
    for ds in args.datasets.split(','):
        records.extend(load_records(ds.strip(), args.num_images))
    rng = np.random.default_rng(args.seed)
    maps_root = ROOT / args.maps
    rows = []
    for rec in tqdm(records, desc='X2 causal'):
        img, mask, per = load_image_mask(rec)
        p0 = predict_probs(model, img, args.device)
        pred = int(p0.argmax())
        ref0 = float(p0[2:].sum())
        conditions = {'ALL': mask}
        for k in ('MA', 'HE', 'EX', 'SE'):
            if per[k].any():
                conditions[k] = per[k]
        conditions['random'] = shifted_mask(mask, rng)
        row = {'dataset': rec['dataset'], 'name': rec['name'],
               'level': rec['level'], 'pred': pred,
               'p0': float(p0[pred]), 'ref0': ref0,
               'correct': int(rec['level'] == pred) if rec['level'] is not None else None,
               'conditions': {}}
        mpath = maps_root / rec['dataset'] / 'density_cam' / f"{rec['name']}.npy"
        epg = float('nan')
        if mpath.exists():
            m = np.load(mpath)
            epg = energy_pointing_game(m, mask)
        row['epg'] = epg
        for name, cmask in conditions.items():
            if not cmask.any():
                continue
            p1 = predict_probs(model, inpaint(img, cmask), args.device)
            row['conditions'][name] = {
                'delta_pred': float(p0[pred] - p1[pred]),
                'delta_ref': float(ref0 - p1[2:].sum()),
                'grade_flip': int(int(p1.argmax()) != pred),
                'p1_pred': float(p1[pred]),
            }
        rows.append(row)

    summary = {}
    for ds in sorted({r['dataset'] for r in rows}):
        sub = [r for r in rows if r['dataset'] == ds]
        summary[ds] = {}
        for cond in ('ALL', 'MA', 'HE', 'EX', 'SE', 'random'):
            vals = [r['conditions'].get(cond, {}).get('delta_pred', np.nan)
                    for r in sub]
            refs = [r['conditions'].get(cond, {}).get('delta_ref', np.nan)
                    for r in sub]
            flips = [r['conditions'].get(cond, {}).get('grade_flip', np.nan)
                     for r in sub]
            summary[ds][cond] = {
                'n': int(np.isfinite(vals).sum()),
                'delta_pred': bootstrap_ci(vals, n_boot=args.bootstrap),
                'delta_ref': bootstrap_ci(refs, n_boot=args.bootstrap),
                'grade_flip_rate': float(np.nanmean(flips)) if np.isfinite(flips).any() else float('nan'),
            }
        for subset_name, fn in [
            ('all', lambda r: True),
            ('correct', lambda r: bool(r.get('correct'))),
        ]:
            ss = [r for r in sub if fn(r)]
            epg = [r['epg'] for r in ss]
            dall = [r['conditions'].get('ALL', {}).get('delta_pred', np.nan)
                    for r in ss]
            ok = np.isfinite(epg) & np.isfinite(dall)
            if ok.sum() >= 3:
                rho = stats.spearmanr(np.array(epg)[ok], np.array(dall)[ok]).statistic
                y = (np.array(dall)[ok] > 0.05).astype(int)
                auc = roc_auc_score(y, np.array(epg)[ok]) if len(set(y)) > 1 else float('nan')
            else:
                rho, auc = float('nan'), float('nan')
            summary[ds][f'epg_corr_{subset_name}'] = {
                'n': int(ok.sum()), 'spearman': float(rho), 'auc_delta_gt_005': float(auc)}

    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': summary, 'per_image': rows}, indent=2))
    print(f'reporte -> {out}')
    for ds, s in summary.items():
        print(ds)
        for k in ('ALL', 'MA', 'random'):
            if k in s:
                print(f"  {k}: dP={s[k]['delta_pred']['mean']:+.4f} "
                      f"dRef={s[k]['delta_ref']['mean']:+.4f} "
                      f"flip={s[k]['grade_flip_rate']:.3f} n={s[k]['n']}")
        print(f"  corr ALL/all: rho={s['epg_corr_all']['spearman']:.3f} "
              f"AUC={s['epg_corr_all']['auc_delta_gt_005']:.3f}")


if __name__ == '__main__':
    main()
