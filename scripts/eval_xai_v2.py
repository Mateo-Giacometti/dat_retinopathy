"""Genera mapas X1 (Deform-CAM v2) y los evalúa con el protocolo X0.

Variantes:
    x1_0       control: densidad_cam actual (copia de maps/density_cam)
    x1_a       atención ponderada por gradiente (agregación fija)
    x1_b       A + Deform-Rollout
    x1_c       offset field solo
    x1_c_full  A + B + C (densidad + offset)
    x1_d       mapa contrastivo (requiere contraste)
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_xai_faithfulness import (  # noqa: E402
    compute_metrics,
    load_image_mask,
    load_model,
    load_records,
    map_path,
    save_map,
    to_tensor,
)
from src.xai.deform_cam_v2 import DeformCAMv2  # noqa: E402

VARIANT_MAP = {
    'x1_a': 'attn_grad_fixed',
    'x1_b': 'attn_grad_rollout',
    'x1_c': 'offset_fixed',
    'x1_c_full': 'density_v2_offset',
    'x1_d': 'contrast',
    'x1_full': 'density_v2_offset',
}


def generate(records, variants, model, device, out: Path, seed: int,
             overwrite: bool = False):
    out.mkdir(parents=True, exist_ok=True)
    cam = DeformCAMv2(model)
    t0 = time.time()
    for i, rec in enumerate(tqdm(records, desc='mapas X1')):
        need = [v for v in variants
                if v != 'x1_0' and (overwrite or not map_path(
                    out, rec['dataset'], v, rec['name']).exists())]
        if 'x1_0' in variants and (overwrite or not map_path(
                out, rec['dataset'], 'x1_0', rec['name']).exists()):
            src = map_path(out, rec['dataset'], 'density_cam', rec['name'])
            dst = map_path(out, rec['dataset'], 'x1_0', rec['name'])
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        if not need:
            continue
        img, _, _ = load_image_mask(rec)
        maps, _, _ = cam.heatmaps(
            to_tensor(img, device), contrast=('x1_d' in need))
        for v in need:
            key = VARIANT_MAP[v]
            m = maps.get(key)
            if m is None:
                raise RuntimeError(f'{v}: mapa {key} no disponible')
            save_map(map_path(out, rec['dataset'], v, rec['name']),
                     m[0].detach().cpu().numpy())
        if i < 3:
            print(f"  {rec['dataset']}/{rec['name']}: {time.time()-t0:.1f}s")
    print(f'mapas X1 listos en {time.time()-t0:.1f}s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/dat_tiny_512/best.pt')
    ap.add_argument('--out', default='checkpoints/dat_tiny_512/xai_v2')
    ap.add_argument('--stage', choices=['maps', 'metrics', 'all'], default='all')
    ap.add_argument('--datasets', default='idrid,ddr')
    ap.add_argument('--variants', default='x1_0,x1_a,x1_b,x1_c,x1_c_full')
    ap.add_argument('--num-images', type=int, default=0)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--road-images', type=int, default=50)
    ap.add_argument('--road-steps', type=int, default=25)
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--stability-images', type=int, default=10)
    ap.add_argument('--sanity-images', type=int, default=10)
    ap.add_argument('--faith-per-dataset', type=int, default=50)
    ap.add_argument('--ig-steps', type=int, default=25)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--overwrite-maps', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    variants = [v.strip() for v in args.variants.split(',') if v.strip()]
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    records = []
    for ds in datasets:
        records.extend(load_records(ds, args.num_images))
    model, _, _ = load_model(str(ROOT / args.checkpoint), args.device)
    print(f'datasets={datasets} n={len(records)} variants={variants}')

    if args.stage in ('maps', 'all'):
        generate(records, variants, model, args.device, out, args.seed,
                 args.overwrite_maps)
    if args.stage in ('metrics', 'all'):
        compute_metrics(
            records, variants, model, args.device, out, args.seed,
            args.steps, args.road_images, args.road_steps, args.bootstrap,
            args.stability_images, args.sanity_images, args.ig_steps,
            reference_method='x1_0', report_name='x1_report.json',
            fidelity_methods=variants,
            faith_per_dataset=args.faith_per_dataset)


if __name__ == '__main__':
    main()
