"""E3.2 — evalúa base HR-FPN + refiner MA sobre candidatos."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_ma_twostage import (  # noqa: E402
    NAMES, extract_candidates, load_classifier, ma_dice, normalize_patch,
    records, score_candidates,
)
from eval_segmenter import dice_iou_aupr, sliding_window_predict_scales  # noqa: E402
from ma_candidates import load_model  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402


def load_refiner(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    a = ck['args']
    model = Segmenter(encoder=a['encoder'], n_classes=1,
                      fpn_channels=a['fpn_channels'],
                      decoder='fpn').to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model


@torch.no_grad()
def score_refiner(model, candidates, device, batch=64):
    if not candidates:
        return []
    outs = []
    for i in range(0, len(candidates), batch):
        x = torch.stack([normalize_patch(c['crop'])
                         for c in candidates[i:i + batch]]).to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=device == 'cuda'):
            logits = model(x)
        p = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
        outs.extend(p)
    return outs


def paste(acc, ref, cx, cy, alpha):
    size = ref.shape[0]
    half = size // 2
    H, W = acc.shape
    x0, y0 = cx - half, cy - half
    x1, y1 = x0 + size, y0 + size
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    cw, ch = x1 - x0, y1 - y0
    if cw <= 0 or ch <= 0:
        return
    src = ref[sy0:sy0 + ch, sx0:sx0 + cw]
    dst = acc[y0:y1, x0:x1]
    acc[y0:y1, x0:x1] = alpha * src + (1.0 - alpha) * dst


def reconstruct(ma, candidates, refs, clf_scores, clf_thr, alpha, threshold,
                dilation=0):
    acc = ma.copy()
    for c, r, s in zip(candidates, refs, clf_scores):
        if s < clf_thr:
            continue
        paste(acc, r, c['cx'], c['cy'], alpha)
    pred = acc >= threshold
    if dilation:
        pred = cv2.dilate(pred.astype('uint8'),
                          np.ones((3, 3), np.uint8),
                          iterations=dilation).astype(bool)
    return pred


def prepare_candidates(ma, img, cls_model, ref_model, device, patch_size,
                       cand_thr):
    cands = extract_candidates(ma, img, patch_size, cand_thr)
    cs = score_candidates(cls_model, cands, device) if cls_model else \
        [1.0] * len(cands)
    rs = score_refiner(ref_model, cands, device)
    return cands, cs, rs


def tune(args, cls_model, ref_model, device):
    recs = records('val', args.datasets)
    if args.max_images:
        recs = recs[:args.max_images]
    clf_grid = [float(x) for x in args.clf_grid.split(',')]
    alpha_grid = [float(x) for x in args.alpha_grid.split(',')]
    thr_grid = [float(x) for x in args.thr_grid.split(',')]
    dil_grid = [int(x) for x in args.dil_grid.split(',')]
    keys = [(c, a, t, d) for c in clf_grid for a in alpha_grid
            for t in thr_grid for d in dil_grid]
    acc_scores = defaultdict(float)
    base = defaultdict(float)
    n_img = 0
    for rec in tqdm(recs, desc='tune refiner'):
        key = f"{rec['dataset']}__{rec['name']}"
        cache = ROOT / args.cache_dir / 'val' / f'{key}.npz'
        if not cache.exists():
            continue
        z = np.load(cache)
        ma = z['ma'].astype('float32')
        gt = z['gt'] > 0
        img = cv2.imread(str(rec['img']))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cands, cs, rs = prepare_candidates(
            ma, img, cls_model, ref_model, device, args.patch_size,
            args.candidate_thr)
        for thr in args.base_grid:
            base[thr] += ma_dice(ma >= thr, gt)
        for cg in clf_grid:
            for a in alpha_grid:
                for thr in thr_grid:
                    for d in dil_grid:
                        pred = reconstruct(ma, cands, rs, cs, cg, a, thr, d)
                        acc_scores[(cg, a, thr, d)] += ma_dice(pred, gt)
        n_img += 1
    if n_img == 0:
        raise SystemExit('No hay cache val')
    base_out = {str(k): v / n_img for k, v in base.items()}
    ranked = sorted(acc_scores.items(), key=lambda kv: kv[1], reverse=True)
    best, val = ranked[0]
    out = {'n_images': n_img, 'base_val_ma_dice': base_out,
           'best': {'clf_thr': best[0], 'alpha': best[1], 'threshold': best[2],
                    'dilation': best[3], 'ma_dice': val / n_img},
           'top10': [{'params': list(k), 'ma_dice': v / n_img}
                     for k, v in ranked[:10]]}
    Path(ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def test(args, base_model, cls_model, ref_model, device, params):
    recs = records('test', args.datasets)
    if args.max_images:
        recs = recs[:args.max_images]
    raw = json.load(open(ROOT / args.thresholds)).get('thresholds')
    name_to_idx = {'MA': 1, 'HE': 2, 'EX': 3, 'SE': 4}
    thrs = {name_to_idx[k]: float(v) for k, v in raw.items()
            if k in name_to_idx}
    agg = defaultdict(list)
    per_ds = defaultdict(lambda: defaultdict(list))
    for rec in tqdm(recs, desc='test refiner'):
        img = cv2.imread(str(rec['img']))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        probs = sliding_window_predict_scales(
            base_model, img, args.patch_size_base, args.stride, device,
            tta=args.tta, scales=None)
        H, W = probs.shape[1], probs.shape[2]
        gt = np.load(rec['mask'])
        if gt.shape[1:] != (H, W):
            gt = np.stack([cv2.resize(gt[c].astype('uint8'), (W, H),
                                      interpolation=cv2.INTER_NEAREST)
                           for c in range(gt.shape[0])]) > 0
        else:
            gt = gt > 0
        ma = probs[1]
        cands, cs, rs = prepare_candidates(
            ma, img, cls_model, ref_model, device, args.patch_size,
            args.candidate_thr)
        pred_ma = reconstruct(ma, cands, rs, cs, params['clf_thr'],
                              params['alpha'], params['threshold'],
                              params['dilation'])
        preds = [pred_ma]
        for c in range(2, 5):
            preds.append(probs[c] >= thrs.get(c, 0.5))
        for c in range(1, 5):
            d, _, _ = dice_iou_aupr(preds[c - 1], gt[c - 1], probs[c])
            agg[NAMES[c]].append(d)
            per_ds[rec['dataset']][NAMES[c]].append(d)
        m = float(np.mean([dice_iou_aupr(preds[c - 1], gt[c - 1], probs[c])[0]
                           for c in range(1, 5)]))
        agg['mean'].append(m)
        per_ds[rec['dataset']]['mean'].append(m)
    out = {'n_images': len(agg['mean']), 'params': params,
           'metrics': {k: {'dice': float(np.mean(v))} for k, v in agg.items()},
           'per_dataset': {ds: {k: float(np.mean(v)) for k, v in d.items()}
                           for ds, d in per_ds.items()}}
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['tune', 'test'], required=True)
    ap.add_argument('--datasets', default='ddr,idrid,tjdr_uwf')
    ap.add_argument('--base-checkpoint', default='checkpoints/seg_hrfpn_512/best.pt')
    ap.add_argument('--classifier', default='checkpoints/ma_stage2/ma_classifier_best.pt')
    ap.add_argument('--refiner', default='checkpoints/ma_stage2/ma_refiner_best.pt')
    ap.add_argument('--cache-dir', default='checkpoints/ma_stage2/cache')
    ap.add_argument('--thresholds',
                    default='checkpoints/seg_hrfpn_512/thresholds_val_p512_s128.json')
    ap.add_argument('--candidate-thr', type=float, default=1e-7)
    ap.add_argument('--patch-size', type=int, default=128)
    ap.add_argument('--patch-size-base', type=int, default=512)
    ap.add_argument('--stride', type=int, default=128)
    ap.add_argument('--tta', action='store_true')
    ap.add_argument('--max-images', type=int, default=0)
    ap.add_argument('--base-grid', default='0.02,0.05,0.1,0.2')
    ap.add_argument('--clf-grid', default='0.0,0.3,0.5,0.7')
    ap.add_argument('--alpha-grid', default='0.3,0.5,0.7,1.0')
    ap.add_argument('--thr-grid', default='0.05,0.1,0.2,0.3,0.5')
    ap.add_argument('--dil-grid', default='0,1')
    ap.add_argument('--params', default='checkpoints/ma_stage2/ma_refiner_val.json')
    ap.add_argument('--out', default='checkpoints/ma_stage2/ma_refiner_test.json')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    args.datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    args.base_grid = [float(x) for x in args.base_grid.split(',')]
    if args.mode == 'tune':
        base_model, _ = load_model(ROOT / args.base_checkpoint, args.device)
    else:
        base_model, _ = load_model(ROOT / args.base_checkpoint, args.device)
    cls_model = load_classifier(ROOT / args.classifier, args.device) \
        if args.classifier else None
    ref_model = load_refiner(ROOT / args.refiner, args.device)
    if args.mode == 'tune':
        tune(args, cls_model, ref_model, args.device)
    else:
        p = json.load(open(ROOT / args.params))['best']
        p['candidate_thr'] = args.candidate_thr
        test(args, base_model, cls_model, ref_model, args.device, p)


if __name__ == '__main__':
    main()
