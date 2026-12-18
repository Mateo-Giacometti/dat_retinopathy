"""Evaluación X0/X1 de explicabilidad: localización, fidelidad y estabilidad.

Etapas:
    maps     genera y cachea mapas por dataset/método
    metrics  calcula PG/EPG, Dice/IoU top-k, coverage, deletion/insertion,
             ROAD, sanity checks, estabilidad y bootstrap
    all      maps + metrics

Uso:
    python scripts/eval_xai_faithfulness.py --stage all \
        --checkpoint checkpoints/dat_tiny_512/best.pt \
        --out checkpoints/dat_tiny_512/xai_v2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.transforms import get_val_transforms
from src.models import build_model
from src.xai.deform_cam import DeformCAM
from src.xai.faithfulness import (
    bootstrap_ci,
    deletion_insertion_curves,
    dice_iou,
    energy_pointing_game,
    lesion_coverage,
    paired_bootstrap_diff,
    pointing_game,
    road_curve,
    spearman_map,
    ssim_map,
    topk_mask,
)
from src.xai.gradcam import (
    gradcam_plus_plus,
    hirescam,
    integrated_gradients,
)

ROOT = Path(__file__).resolve().parents[1]
IDRID_IMG = ROOT / 'data/processed/idrid_512'
IDRID_MASK = ROOT / 'data/processed/idrid_masks_512'
IDRID_CSV = ROOT / 'data/splits/idrid_seg.csv'
DDR_IMG = ROOT / 'data/processed/ddr_seg_512'
DDR_MASK = ROOT / 'data/processed/ddr_masks_512'
TEST_CSV = ROOT / 'data/splits/seg_fullres_test.csv'

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
LESIONS = ['MA', 'HE', 'EX', 'SE']
TOPK = [1, 5, 10, 20]


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT,
            text=True).strip()
    except Exception:
        return 'unknown'


def load_model(checkpoint: str, device: str):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    cfg['model']['img_size'] = 512
    model = build_model({**cfg['model'], 'pretrained': None})
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval(), cfg, ckpt


def build_random_model(cfg: dict, device: str):
    model = build_model({**cfg['model'], 'pretrained': None})
    return model.to(device).eval()


def load_records(dataset: str, num_images: int = 0) -> list[dict]:
    recs = []
    if dataset == 'idrid':
        # level vacio = sin grado confiable: sirve para lo que no usa el grado
        df = pd.read_csv(IDRID_CSV)
        for _, r in df.iterrows():
            recs.append({
                'dataset': 'idrid',
                'name': str(r['image']),
                'img': IDRID_IMG / f"{r['image']}.jpg",
                'mask_dir': IDRID_MASK,
                'level': int(r['level']) if pd.notna(r['level']) else None,
            })
    elif dataset == 'ddr':
        df = pd.read_csv(TEST_CSV)
        df = df[df['dataset'] == 'ddr']
        grades = pd.read_csv(ROOT / 'data/ddr/DR_grading.csv')
        grades['name'] = grades['id_code'].astype(str).str.replace(
            r'\.jpg$', '', regex=True)
        lv = dict(zip(grades['name'], grades['diagnosis']))
        for _, r in df.iterrows():
            name = str(r['image'])
            recs.append({
                'dataset': 'ddr',
                'name': name,
                'img': DDR_IMG / f'{name}.jpg',
                'mask_dir': DDR_MASK,
                'level': int(lv[name]) if name in lv else None,
            })
    else:
        raise ValueError(f'dataset desconocido: {dataset}')
    if num_images:
        recs = recs[:num_images]
    return recs


def _even_subset(items: list, n: int) -> list:
    if n <= 0:
        return []
    if len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in idx]


def select_fidelity_records(records: list[dict], per_dataset: int = 50) -> list[dict]:
    out = []
    for ds in sorted({r['dataset'] for r in records}):
        ds_recs = [r for r in records if r['dataset'] == ds]
        if ds == 'idrid':
            ds_recs = [r for r in ds_recs if r['level'] is not None]
            groups = {}
            for r in ds_recs:
                groups.setdefault(r['level'], []).append(r)
            alloc = {}
            total = len(ds_recs)
            for lvl, vals in groups.items():
                alloc[lvl] = max(1, int(round(per_dataset * len(vals) / total)))
            while sum(alloc.values()) > per_dataset:
                lvl = max((k for k in alloc if alloc[k] > 1),
                          key=lambda k: alloc[k], default=None)
                if lvl is None:
                    break
                alloc[lvl] -= 1
            while sum(alloc.values()) < per_dataset:
                lvl = max(groups, key=lambda k: len(groups[k]) - alloc[k])
                if alloc.get(lvl, 0) >= len(groups[lvl]):
                    break
                alloc[lvl] = alloc.get(lvl, 0) + 1
            for lvl in sorted(groups):
                out.extend(_even_subset(groups[lvl], alloc.get(lvl, 0)))
        else:
            out.extend(_even_subset(ds_recs, per_dataset))
    return out


def load_image_mask(rec: dict):
    img = cv2.imread(str(rec['img']))
    if img is None:
        raise FileNotFoundError(rec['img'])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mask = cv2.imread(str(rec['mask_dir'] / 'ALL' / f"{rec['name']}.png"), 0)
    if mask is None:
        raise FileNotFoundError(rec['mask_dir'] / 'ALL' / f"{rec['name']}.png")
    mask = mask > 0
    per = {}
    for lesion in LESIONS:
        p = rec['mask_dir'] / lesion / f"{rec['name']}.png"
        m = cv2.imread(str(p), 0) if p.exists() else None
        per[lesion] = (m > 0) if m is not None else np.zeros_like(mask)
    return img, mask, per


def to_tensor(img: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(img.transpose(2, 0, 1)).float()
    x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
    return x.unsqueeze(0).to(device)


def predict(model, img: np.ndarray, device: str) -> tuple[int, np.ndarray]:
    x = to_tensor(img, device)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16,
                                         enabled=device.startswith('cuda')):
        probs = F.softmax(model(x).float(), dim=1)[0].cpu().numpy()
    return int(probs.argmax()), probs


def make_prob_fn(model, device: str, batch_size: int = 16):
    def prob_fn(images: np.ndarray) -> np.ndarray:
        out = []
        for start in range(0, len(images), batch_size):
            chunk = images[start:start + batch_size]
            x = torch.from_numpy(chunk.transpose(0, 3, 1, 2)).float()
            x = (x - torch.tensor(MEAN)[None, :, None, None]) / \
                torch.tensor(STD)[None, :, None, None]
            x = x.to(device)
            with torch.no_grad(), torch.autocast(
                    'cuda', dtype=torch.bfloat16,
                    enabled=device.startswith('cuda')):
                p = F.softmax(model(x).float(), dim=1).cpu().numpy()
            out.append(p)
        return np.concatenate(out, axis=0)
    return prob_fn


def map_path(out: Path, dataset: str, method: str, name: str) -> Path:
    return out / 'maps' / dataset / method / f'{name}.npy'


def save_map(path: Path, m: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(m, dtype=np.float32))


def load_map(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32)


def single_map(model, img: np.ndarray, method: str, device: str,
               seed: int, ig_steps: int = 25) -> np.ndarray:
    if method == 'x1_0':
        method = 'density_cam'
    x = to_tensor(img, device)
    if method == 'density':
        dc = DeformCAM(model)
        maps, _ = dc.heatmaps(x)
        return maps['density'][0].cpu().numpy()
    if method == 'density_cam':
        dc = DeformCAM(model)
        maps, _ = dc.heatmaps(x)
        return maps['density_cam'][0].cpu().numpy()
    if method == 'gradcam++':
        m, _ = gradcam_plus_plus(model, x)
        return m.numpy()
    if method == 'hirescam':
        m, _ = hirescam(model, x)
        return m.numpy()
    if method == 'ig':
        m, _ = integrated_gradients(model, x, steps=ig_steps)
        return m.numpy()
    if method == 'random':
        rng = np.random.default_rng(seed)
        return rng.random((img.shape[0], img.shape[1])).astype(np.float32)
    if method == 'center':
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        cy, cx = (img.shape[0] - 1) / 2.0, (img.shape[1] - 1) / 2.0
        sigma = min(img.shape[:2]) / 4.0
        m = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2)))
        return m.astype(np.float32)
    if method.startswith('x1_'):
        from src.xai.deform_cam_v2 import DeformCAMv2
        cam = DeformCAMv2(model)
        want = {
            'x1_a': 'attn_grad_fixed',
            'x1_b': 'attn_grad_rollout',
            'x1_c': 'offset_fixed',
            'x1_c_full': 'density_v2_offset',
            'x1_d': 'contrast',
            'x1_full': 'density_v2_offset',
        }.get(method)
        if want is None:
            raise ValueError(f'variante X1 desconocida: {method}')
        maps, _, _ = cam.heatmaps(x, contrast=(method == 'x1_d'))
        m = maps.get(want)
        if m is None:
            raise RuntimeError(f'{method}: mapa {want} no disponible')
        return m[0].detach().cpu().numpy()
    raise ValueError(f'método desconocido: {method}')


def generate_maps(records: list[dict], methods: list[str], model, device: str,
                  out: Path, seed: int, ig_steps: int, overwrite: bool = False):
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    dc = DeformCAM(model)
    for i, rec in enumerate(tqdm(records, desc='mapas')):
        img, _, _ = load_image_mask(rec)
        pending = [m for m in methods
                   if overwrite or not map_path(out, rec['dataset'], m, rec['name']).exists()]
        if not pending:
            continue
        native = [m for m in pending if m in ('density', 'density_cam')]
        if native:
            maps, _ = dc.heatmaps(to_tensor(img, device))
            for m in native:
                save_map(map_path(out, rec['dataset'], m, rec['name']),
                         maps[m][0].cpu().numpy())
        for m in pending:
            if m in ('density', 'density_cam'):
                continue
            t0 = time.time()
            mm = single_map(model, img, m, device, seed + i, ig_steps)
            save_map(map_path(out, rec['dataset'], m, rec['name']), mm)
            if i < 3:
                print(f"  {rec['dataset']}/{m}/{rec['name']}: {time.time()-t0:.2f}s")
    meta = {
        'checkpoint': str(model.__class__.__name__),
        'git': git_hash(),
        'seed': seed,
        'methods': methods,
        'datasets': sorted({r['dataset'] for r in records}),
        'n_images': len(records),
        'elapsed_s': round(time.time() - t_start, 2),
        'finished': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    (out / 'maps_meta.json').write_text(json.dumps(meta, indent=2))


def _append(result: dict, dataset: str, method: str, metric: str, value):
    result.setdefault(dataset, {}).setdefault(method, {}).setdefault(metric, []).append(value)


def compute_metrics(records: list[dict], methods: list[str], model, device: str,
                    out: Path, seed: int, steps: int, road_images: int,
                    road_steps: int, n_boot: int, stability_images: int,
                    sanity_images: int, ig_steps: int,
                    reference_method: str = 'density_cam',
                    report_name: str = 'x0_report.json',
                    fidelity_methods: list[str] | None = None,
                    faith_per_dataset: int = 50):
    prob_fn = make_prob_fn(model, device)
    rng = np.random.default_rng(seed)
    per_image = {}
    curves = {}
    fidelity_records = select_fidelity_records(records, faith_per_dataset)
    fidelity_names = {f"{r['dataset']}/{r['name']}" for r in fidelity_records}
    road_records = []
    total = max(1, len(fidelity_records))
    for ds in sorted({r['dataset'] for r in fidelity_records}):
        ds_recs = [r for r in fidelity_records if r['dataset'] == ds]
        n_ds = max(1, int(round(road_images * len(ds_recs) / total)))
        step = max(1, len(ds_recs) // n_ds)
        road_records.extend(ds_recs[::step][:n_ds])
    road_names = {f"{r['dataset']}/{r['name']}" for r in road_records}
    if fidelity_methods is None:
        fidelity_methods = ['density', 'density_cam', 'gradcam++',
                            'hirescam', 'ig']
    fidelity_methods = set(fidelity_methods)

    for rec in tqdm(records, desc='métricas'):
        img, mask, per = load_image_mask(rec)
        pred, _ = predict(model, img, device)
        if rec['level'] is not None:
            correct = int(pred == rec['level'])
        else:
            correct = None
        blur = cv2.GaussianBlur(
            (img * 255).round().astype(np.uint8), (0, 0), sigmaX=15
        ).astype(np.float32) / 255.0

        for method in methods:
            p = map_path(out, rec['dataset'], method, rec['name'])
            if not p.exists():
                continue
            m = load_map(p)
            key = f"{rec['dataset']}/{method}/{rec['name']}"
            row = {
                'name': rec['name'], 'dataset': rec['dataset'],
                'level': rec['level'], 'pred': pred, 'correct': correct,
                'pg': pointing_game(m, mask),
                'epg': energy_pointing_game(m, mask),
                'lesion': {},
            }
            for k in TOPK:
                d, iou = dice_iou(topk_mask(m, k), mask)
                row[f'dice@{k}'] = d
                row[f'iou@{k}'] = iou
            cov = lesion_coverage(m, mask, 10)
            row['coverage@10'] = cov['coverage']
            row['pixel_coverage@10'] = cov['pixel_coverage']
            row['n_lesions'] = cov['n_lesions']

            for lesion, lm in per.items():
                if not lm.any():
                    continue
                row['lesion'].setdefault(lesion, {})
                row['lesion'][lesion]['pg'] = pointing_game(m, lm)
                row['lesion'][lesion]['epg'] = energy_pointing_game(m, lm)
                d10, _ = dice_iou(topk_mask(m, 10), lm)
                row['lesion'][lesion]['dice@10'] = d10
                row['lesion'][lesion]['coverage@10'] = lesion_coverage(m, lm, 10)['coverage']

            fid_key = f"{rec['dataset']}/{rec['name']}"
            do_fid = (fid_key in fidelity_names) and (method in fidelity_methods)
            if do_fid:
                di = deletion_insertion_curves(
                    prob_fn, img, m, target=pred, baseline=blur,
                    steps=steps, batch_size=16)
                row['deletion_auc'] = di['deletion_auc']
                row['insertion_auc'] = di['insertion_auc']
                row['aopc'] = di['aopc']
                row['p0'] = di['p0']
                curves.setdefault(f"{rec['dataset']}/{method}", {
                    'fractions': di['fractions'],
                    'deletion': [], 'insertion': [], 'road': [],
                })
                curves[f"{rec['dataset']}/{method}"]['deletion'].append(di['deletion_probs'])
                curves[f"{rec['dataset']}/{method}"]['insertion'].append(di['insertion_probs'])
                if fid_key in road_names:
                    road = road_curve(
                        prob_fn, img, m, target=pred, steps=road_steps,
                        seed=seed + len(per_image), batch_size=16)
                    row['road_auc'] = road['road_auc']
                    curves[f"{rec['dataset']}/{method}"]['road'].append(road['probs'])
                else:
                    row['road_auc'] = float('nan')
            else:
                row['deletion_auc'] = float('nan')
                row['insertion_auc'] = float('nan')
                row['aopc'] = float('nan')
                row['p0'] = float('nan')
                row['road_auc'] = float('nan')
            per_image[key] = row

    summary = {}
    for key, row in per_image.items():
        dataset, method, _ = key.split('/', 2)
        for metric in ['pg', 'epg', 'deletion_auc', 'insertion_auc', 'aopc',
                       'road_auc', 'coverage@10', 'pixel_coverage@10'] + \
                      [f'dice@{k}' for k in TOPK] + [f'iou@{k}' for k in TOPK]:
            val = row.get(metric, float('nan'))
            _append(summary, dataset, method, metric, val)
        for lesion, vals in row.get('lesion', {}).items():
            for metric, val in vals.items():
                summary.setdefault(dataset, {}).setdefault(method, {}) \
                    .setdefault('by_lesion', {}).setdefault(lesion, {}) \
                    .setdefault(metric, []).append(val)
    summary_ci = {}
    for dataset, md in summary.items():
        for method, metrics in md.items():
            for metric, vals in metrics.items():
                if metric == 'by_lesion':
                    continue
                summary_ci.setdefault(dataset, {}).setdefault(method, {})[metric] = \
                    bootstrap_ci(vals, n_boot=n_boot, seed=seed)
            if 'by_lesion' in metrics:
                for lesion, lm in metrics['by_lesion'].items():
                    for metric, vals in lm.items():
                        summary_ci[dataset][method].setdefault('by_lesion', {}) \
                            .setdefault(lesion, {})[metric] = \
                            bootstrap_ci(vals, n_boot=n_boot, seed=seed)

    comparisons = {}
    for dataset, md in summary.items():
        if reference_method not in md:
            continue
        for method, metrics in md.items():
            if method == reference_method:
                continue
            for metric in ['epg', 'deletion_auc', 'insertion_auc', 'road_auc']:
                a = metrics.get(metric)
                b = md[reference_method].get(metric)
                if not a or not b:
                    continue
                comparisons.setdefault(dataset, {}).setdefault(method, {})[metric] = \
                    paired_bootstrap_diff(a, b, n_boot=n_boot, seed=seed)

    curves_mean = {}
    for key, c in curves.items():
        curves_mean[key] = {
            'fractions': c['fractions'],
            'deletion': np.nanmean(np.stack(c['deletion']), axis=0).tolist()
            if c['deletion'] else [],
            'insertion': np.nanmean(np.stack(c['insertion']), axis=0).tolist()
            if c['insertion'] else [],
            'road': np.nanmean(np.stack(c['road']), axis=0).tolist()
            if c['road'] else [],
        }

    sanity = run_sanity(records, methods, model, device, out, cfg=None,
                        n_images=sanity_images, seed=seed, ig_steps=ig_steps)
    stability = run_stability(records, methods, model, device, out,
                              n_images=stability_images, seed=seed,
                              ig_steps=ig_steps)

    report = {
        'meta': {
            'git': git_hash(),
            'checkpoint': 'checkpoints/dat_tiny_512/best.pt',
            'seed': seed,
            'steps': steps,
            'road_steps': road_steps,
            'road_impl': 'inpaint_telea_plus_noise (aproximacion ROAD)',
            'n_boot': n_boot,
            'methods': methods,
            'datasets': sorted({r['dataset'] for r in records}),
            'n_images': len(records),
            'fidelity': {
                'n_per_dataset': faith_per_dataset,
                'n_total': len(fidelity_records),
                'methods': sorted(fidelity_methods),
                'names': sorted(fidelity_names),
                'road_names': sorted(road_names),
                'steps': steps,
                'road_steps': road_steps,
            },
        },
        'summary': summary_ci,
        'comparisons': comparisons,
        'curves_mean': curves_mean,
        'sanity': sanity,
        'stability': stability,
        'per_image': per_image,
    }
    report_path = out / report_name
    report_path.write_text(json.dumps(report, indent=2))
    print(f"reporte -> {report_path}")
    return report


def run_sanity(records, methods, model, device, out: Path, cfg, n_images: int,
               seed: int, ig_steps: int):
    if n_images <= 0:
        return {}
    selected = records[:n_images]
    try:
        ckpt = torch.load(ROOT / 'checkpoints/dat_tiny_512/best.pt',
                          map_location='cpu', weights_only=False)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        random_model = build_random_model(ckpt['config'], device)
    except Exception as exc:
        print(f'sanity: no se pudo construir modelo random: {exc}')
        return {}
    res = {}
    for method in methods:
        if method not in ('density', 'density_cam', 'gradcam++', 'hirescam',
                          'ig') and not method.startswith('x1_'):
            continue
        vals = []
        for i, rec in enumerate(tqdm(selected, desc=f'sanity {method}')):
            p = map_path(out, rec['dataset'], method, rec['name'])
            if not p.exists():
                continue
            img, _, _ = load_image_mask(rec)
            trained = load_map(p)
            rand = single_map(random_model, img, method, device, seed + i,
                              ig_steps)
            vals.append(spearman_map(trained, rand))
        res[method] = {
            'spearman_mean': float(np.nanmean(vals)) if vals else float('nan'),
            'n': len(vals),
        }
    return res


def _transform_image(img: np.ndarray, kind: str, rng, quality: int = 70):
    if kind == 'flip_h':
        return img[:, ::-1].copy(), 'flip_h'
    if kind == 'flip_v':
        return img[::-1, :].copy(), 'flip_v'
    if kind == 'noise':
        return np.clip(img + rng.normal(0, 0.02, img.shape).astype(np.float32),
                       0, 1), None
    if kind == 'jpeg':
        u8 = (img * 255).round().astype(np.uint8)
        bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return img, None
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, None
    raise ValueError(kind)


def run_stability(records, methods, model, device, out: Path, n_images: int,
                  seed: int, ig_steps: int):
    if n_images <= 0:
        return {}
    selected = records[:n_images]
    rng = np.random.default_rng(seed)
    res = {}
    for method in methods:
        if method in ('random', 'center'):
            continue
        rows = {k: [] for k in ('flip_h', 'flip_v', 'noise', 'jpeg')}
        for i, rec in enumerate(tqdm(selected, desc=f'estab {method}')):
            p = map_path(out, rec['dataset'], method, rec['name'])
            if not p.exists():
                continue
            img, _, _ = load_image_mask(rec)
            base = load_map(p)
            for kind in rows:
                timg, inverse = _transform_image(img, kind, rng)
                m = single_map(model, timg, method, device, seed + i, ig_steps)
                if inverse == 'flip_h':
                    m = m[:, ::-1]
                elif inverse == 'flip_v':
                    m = m[::-1, :]
                rows[kind].append(spearman_map(base, m))
        res[method] = {
            f'{k}_spearman': float(np.nanmean(v)) if v else float('nan')
            for k, v in rows.items()
        }
        res[method]['n'] = len(rows['flip_h'])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/dat_tiny_512/best.pt')
    ap.add_argument('--out', default='checkpoints/dat_tiny_512/xai_v2')
    ap.add_argument('--stage', choices=['maps', 'metrics', 'all'], default='all')
    ap.add_argument('--datasets', default='idrid,ddr')
    ap.add_argument('--methods',
                    default='density,density_cam,gradcam++,hirescam,ig,random,center')
    ap.add_argument('--num-images', type=int, default=0)
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--road-images', type=int, default=50)
    ap.add_argument('--road-steps', type=int, default=50)
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--stability-images', type=int, default=20)
    ap.add_argument('--sanity-images', type=int, default=20)
    ap.add_argument('--faith-per-dataset', type=int, default=50)
    ap.add_argument('--fidelity-methods',
                    default='density,density_cam,gradcam++,hirescam,ig')
    ap.add_argument('--ig-steps', type=int, default=25)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--overwrite-maps', action='store_true')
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

    model, cfg, _ = load_model(str(ROOT / args.checkpoint), args.device)
    print(f'datasets={datasets} n={len(records)} methods={methods}')
    if args.stage in ('maps', 'all'):
        generate_maps(records, methods, model, args.device, out, args.seed,
                      args.ig_steps, args.overwrite_maps)
    if args.stage in ('metrics', 'all'):
        compute_metrics(records, methods, model, args.device, out, args.seed,
                        args.steps, args.road_images, args.road_steps,
                        args.bootstrap, args.stability_images,
                        args.sanity_images, args.ig_steps,
                        fidelity_methods=[m.strip() for m in
                                          args.fidelity_methods.split(',')
                                          if m.strip()],
                        faith_per_dataset=args.faith_per_dataset)


if __name__ == '__main__':
    main()
