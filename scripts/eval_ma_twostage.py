"""E3.1 — evalúa base HR-FPN + clasificador de candidatos MA."""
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

from eval_segmenter import dice_iou_aupr, sliding_window_predict_scales  # noqa: E402
from ma_candidates import load_model  # noqa: E402
from prepare_ma_candidates import crop_with_pad  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NAMES = ['bg', 'MA', 'HE', 'EX', 'SE']


def records(split, datasets):
    csv = ROOT / f'data/splits/seg_fullres_{split}.csv'
    df = pd.read_csv(csv)
    df = df[df['dataset'].isin(datasets)]
    sub = 'train' if split == 'val' else 'test'
    out = []
    for _, r in df.iterrows():
        ds, name = r['dataset'], r['image']
        img = ROOT / f'data/processed/seg_fullres/{ds}/{sub}/images/{name}.jpg'
        mask = ROOT / f'data/processed/seg_fullres/{ds}/{sub}/masks/{name}.npy'
        if img.exists() and mask.exists():
            out.append({'dataset': ds, 'name': name, 'img': img, 'mask': mask})
    return out


def load_classifier(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    import timm
    model = timm.create_model(ck['args']['model'], pretrained=False,
                              num_classes=1).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model


def normalize_patch(patch):
    x = (patch.astype('float32') / 255.0 - MEAN) / STD
    return torch.from_numpy(x).permute(2, 0, 1)


def extract_candidates(ma, img, patch_size, thr):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (ma >= thr).astype('uint8'), connectivity=8)
    out = []
    H, W = ma.shape
    for i in range(1, n):
        x, y, w, h = [int(v) for v in stats[i, :4]]
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        comp = labels[y:y + h, x:x + w] == i
        ys, xs = np.where(comp)
        k = int(np.argmax(ma[y:y + h, x:x + w][ys, xs]))
        cy, cx = y + int(ys[k]), x + int(xs[k])
        crop = crop_with_pad(img, cx, cy, patch_size)
        out.append({'bbox': (x, y, w, h), 'comp': comp,
                    'ma': ma[y:y + h, x:x + w], 'cx': cx, 'cy': cy,
                    'area': area, 'crop': crop})
    return out


@torch.no_grad()
def score_candidates(model, candidates, device, batch_size=128):
    if not candidates:
        return []
    batches = []
    for c in candidates:
        batches.append(normalize_patch(c['crop']))
    scores = []
    for i in range(0, len(batches), batch_size):
        x = torch.stack(batches[i:i + batch_size]).to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=device == 'cuda'):
            logits = model(x).squeeze(1)
        scores.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
    return scores


def apply_candidates(ma, base_thr, candidates, clf_thr, pixel_thr, dilation):
    if base_thr > 0:
        pred = ma >= base_thr
    else:
        pred = np.zeros(ma.shape, dtype=bool)
    kernel = np.ones((3, 3), np.uint8)
    for c in candidates:
        if c['score'] < clf_thr:
            continue
        reg = c['comp'] & (c['ma'] >= pixel_thr)
        if dilation:
            reg = cv2.dilate(reg.astype('uint8'), kernel,
                             iterations=dilation).astype(bool)
        x, y, w, h = c['bbox']
        pred[y:y + h, x:x + w] |= reg
    return pred


def ma_dice(pred, gt):
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    inter = np.logical_and(pred, gt).sum()
    return float(2 * inter / (pred.sum() + gt.sum() + 1e-8))


def val_tune(args, model, cls_model, device):
    recs = records('val', args.datasets)
    if args.max_images:
        recs = recs[:args.max_images]
    base_grid = args.base_grid
    clf_grid = args.clf_grid
    pix_grid = args.pix_grid
    dil_grid = args.dil_grid
    keys = [(b, c, p, d) for b in base_grid for c in clf_grid
            for p in pix_grid for d in dil_grid]
    scores = {k: 0.0 for k in keys}
    base_scores = {b: 0.0 for b in base_grid}
    n_img = 0
    for rec in tqdm(recs, desc='tune MA two-stage'):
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
        cands = extract_candidates(ma, img, args.patch_size,
                                   args.candidate_thr)
        sc = score_candidates(cls_model, cands, device)
        for c, s in zip(cands, sc):
            c['score'] = s
        for b in base_grid:
            bp = (ma >= b) if b > 0 else np.zeros(ma.shape, dtype=bool)
            base_scores[b] += ma_dice(bp, gt)
            for cthr in clf_grid:
                for pthr in pix_grid:
                    for d in dil_grid:
                        pred = apply_candidates(ma, b, cands, cthr, pthr, d)
                        scores[(b, cthr, pthr, d)] += ma_dice(pred, gt)
        n_img += 1
    if n_img == 0:
        raise SystemExit('No hay cache val; correr scripts/cache_ma_probs.py')
    base_out = {str(b): base_scores[b] / n_img for b in base_grid}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_key, best_sum = ranked[0]
    out = {
        'n_images': n_img,
        'base_val_ma_dice': base_out,
        'best': {'base_thr': best_key[0], 'clf_thr': best_key[1],
                 'pixel_thr': best_key[2], 'dilation': best_key[3],
                 'ma_dice': best_sum / n_img},
        'top10': [{'params': list(k), 'ma_dice': v / n_img}
                  for k, v in ranked[:10]],
    }
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


def test_eval(args, model, cls_model, device, params):
    recs = records('test', args.datasets)
    if args.max_images:
        recs = recs[:args.max_images]
    raw = json.load(open(ROOT / args.thresholds))
    raw = raw.get('thresholds', raw)
    name_to_idx = {'MA': 1, 'HE': 2, 'EX': 3, 'SE': 4}
    thrs = {name_to_idx[k]: float(v) for k, v in raw.items()
            if k in name_to_idx}
    agg = defaultdict(list)
    per_ds = defaultdict(lambda: defaultdict(list))
    for rec in tqdm(recs, desc='test MA two-stage'):
        img = cv2.imread(str(rec['img']))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        probs = sliding_window_predict_scales(
            model, img, args.patch_size_base, args.stride, device,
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
        cands = extract_candidates(ma, img, args.patch_size,
                                   params['candidate_thr'])
        sc = score_candidates(cls_model, cands, device)
        for c, s in zip(cands, sc):
            c['score'] = s
        pred_ma = apply_candidates(ma, params['base_thr'], cands,
                                   params['clf_thr'], params['pixel_thr'],
                                   params['dilation'])
        preds = [pred_ma]
        for c in range(2, 5):
            preds.append(probs[c] >= thrs.get(c, 0.5))
        ds = rec['dataset']
        for c in range(1, 5):
            d, iou, aupr = dice_iou_aupr(preds[c - 1], gt[c - 1],
                                         probs[c])
            agg[NAMES[c]].append(d)
            per_ds[ds][NAMES[c]].append(d)
        agg['mean'].append(float(np.mean([dice_iou_aupr(
            preds[c - 1], gt[c - 1], probs[c])[0]
            for c in range(1, 5)])))
        per_ds[ds]['mean'].append(agg['mean'][-1])
    out = {'n_images': len(agg['mean']), 'params': params,
           'metrics': {k: {'dice': float(np.mean(v))} for k, v in agg.items()},
           'per_dataset': {ds: {k: float(np.mean(v)) for k, v in d.items()}
                           for ds, d in per_ds.items()}}
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['tune', 'test'], required=True)
    ap.add_argument('--split', default='val')
    ap.add_argument('--datasets', default='ddr,idrid,tjdr_uwf')
    ap.add_argument('--base-checkpoint', default='checkpoints/seg_hrfpn_512/best.pt')
    ap.add_argument('--classifier',
                    default='checkpoints/ma_stage2/ma_classifier_best.pt')
    ap.add_argument('--cache-dir', default='checkpoints/ma_stage2/cache')
    ap.add_argument('--thresholds',
                    default='checkpoints/seg_hrfpn_512/thresholds_val_p512_s128.json')
    ap.add_argument('--candidate-thr', type=float, default=1e-6)
    ap.add_argument('--patch-size', type=int, default=128)
    ap.add_argument('--patch-size-base', type=int, default=512)
    ap.add_argument('--stride', type=int, default=128)
    ap.add_argument('--tta', action='store_true')
    ap.add_argument('--max-images', type=int, default=0)
    ap.add_argument('--params', default='checkpoints/ma_stage2/ma_twostage_val.json')
    ap.add_argument('--out', default='checkpoints/ma_stage2/ma_twostage_test.json')
    ap.add_argument('--base-grid', default='0.02,0.05,0.1,0.2')
    ap.add_argument('--clf-grid', default='0.2,0.3,0.4,0.5,0.6,0.7,0.8')
    ap.add_argument('--pix-grid', default='0.0,0.001,0.005,0.01,0.05')
    ap.add_argument('--dil-grid', default='0,1,2')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    args.datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    args.base_grid = [float(x) for x in args.base_grid.split(',')]
    args.clf_grid = [float(x) for x in args.clf_grid.split(',')]
    args.pix_grid = [float(x) for x in args.pix_grid.split(',')]
    args.dil_grid = [int(x) for x in args.dil_grid.split(',')]
    base_model, _ = load_model(ROOT / args.base_checkpoint, args.device)
    cls_model = load_classifier(ROOT / args.classifier, args.device)
    if args.mode == 'tune':
        val_tune(args, base_model, cls_model, args.device)
    else:
        p = json.load(open(ROOT / args.params))['best']
        p['candidate_thr'] = args.candidate_thr
        test_eval(args, base_model, cls_model, args.device, p)


if __name__ == '__main__':
    main()
