"""Evaluacion cuantitativa de explicabilidad (Pointing Game / Energy Pointing Game).

Compara sobre IDRiD (81 imagenes con mascaras de lesion):
  - Deform-CAM (variantes density y density_cam)   [nativo, propuesto]
  - Grad-CAM++ y Integrated Gradients              [post-hoc, referencia]

Metricas (Zhang et al. 2018 / Wang et al. 2020):
  - Pointing Game: hit si el argmax del mapa cae dentro de una lesion real.
  - Energy-Based Pointing Game: fraccion de la energia del mapa dentro de lesiones.

Uso:
    python scripts/eval_xai.py --checkpoint checkpoints/dat_tiny_512/best.pt \
        --out checkpoints/dat_tiny_512/xai
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.transforms import get_val_transforms
from src.models import build_model
from src.xai.deform_cam import DeformCAM
from src.xai.gradcam import gradcam_plus_plus, integrated_gradients

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDRID_CSV = os.path.join(ROOT, 'data/splits/idrid_seg.csv')
IDRID_IMG = os.path.join(ROOT, 'data/processed/idrid_512')
MASK_DIR = os.path.join(ROOT, 'data/processed/idrid_masks_512', 'ALL')


def pointing_game(map2d: np.ndarray, mask: np.ndarray) -> bool:
    arg = np.unravel_index(np.argmax(map2d), map2d.shape)
    return bool(mask[arg] > 0)


def energy_pointing_game(map2d: np.ndarray, mask: np.ndarray) -> float:
    total = map2d.sum()
    if total <= 0:
        return 0.0
    return float((map2d * mask).sum() / total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--steps-ig', type=int, default=25)
    ap.add_argument('--grid-size', type=int, default=128)
    ap.add_argument('--num-images', type=int, default=0, help='0 = todas')
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    cfg['model']['img_size'] = 512
    model = build_model({**cfg['model'], 'pretrained': None})
    model.load_state_dict(ckpt['model'])
    model.cuda().eval()

    df = pd.read_csv(IDRID_CSV).dropna(subset=['level'])
    if args.num_images:
        df = df.head(args.num_images)

    dc = DeformCAM(model, grid_size=args.grid_size)
    tf = get_val_transforms(512)

    methods = ['density', 'density_cam', 'gradcam++', 'ig']
    results = {m: {'pointing': [], 'energy': [], 'hit': [], 'cls': []} for m in methods}
    examples = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc='eval XAI'):
        name = row['image']
        img = cv2.imread(os.path.join(IDRID_IMG, f'{name}.jpg'))
        if img is None:
            continue
        x = tf(image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))['image'].unsqueeze(0).cuda()
        mask = cv2.imread(os.path.join(MASK_DIR, f'{name}.png'), 0) > 0

        with torch.no_grad():
            pred = int(model(x).argmax(dim=1)[0])

        maps, _ = dc.heatmaps(x)
        gcam, _ = gradcam_plus_plus(model, x)
        torch.cuda.empty_cache()
        igmap, _ = integrated_gradients(model, x, steps=args.steps_ig)

        all_maps = {'density': maps['density'][0].cpu().numpy(),
                    'density_cam': maps['density_cam'][0].cpu().numpy(),
                    'gradcam++': gcam.numpy(), 'ig': igmap.numpy()}

        for m in methods:
            map2d = all_maps[m]
            results[m]['pointing'].append(pointing_game(map2d, mask))
            results[m]['energy'].append(energy_pointing_game(map2d, mask))
            results[m]['cls'].append(pred)

        if len(examples) < 8 and mask.sum() > 0:
            examples.append({'name': name, 'level': row['level'], 'pred': pred,
                             'mask': mask.astype('uint8'), 'maps': all_maps,
                             'img': cv2.cvtColor(img, cv2.COLOR_BGR2RGB)})
        del maps, gcam, igmap, all_maps, mask, img, x
        torch.cuda.empty_cache()
        import gc
        gc.collect()

    # ---- reporte ----
    report = {}
    for m in methods:
        pg = np.mean(results[m]['pointing'])
        epg = np.mean(results[m]['energy'])
        report[m] = {'pointing_game': float(pg), 'energy_pointing_game': float(epg)}
        print(f'{m:12s} | pointing {pg:.3f} | energy {epg:.3f}')

    # subconjunto con RD >= 1 (hay lesion real esperable)
    sub_idx = [i for i in range(len(df)) if df.iloc[i]['level'] >= 1]
    print(f'\n-- solo RD >= 1 ({len(sub_idx)} imagenes) --')
    for m in methods:
        p = [results[m]['pointing'][i] for i in sub_idx]
        e = [results[m]['energy'][i] for i in sub_idx]
        print(f'{m:12s} | pointing {np.mean(p):.3f} | energy {np.mean(e):.3f}')

    out_dir = args.out or os.path.dirname(args.checkpoint)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'xai_report.json'), 'w') as f:
        json.dump({'n_images': len(df), 'methods': report}, f, indent=2)

    # ---- figura de ejemplos ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(examples)
    fig, axes = plt.subplots(n, 5, figsize=(5 * 3.2, n * 3.2))
    if n == 1:
        axes = axes[None, :]
    for i, ex in enumerate(examples):
        axes[i, 0].imshow(ex['img'])
        axes[i, 0].set_title(f"{ex['name']} (gt {ex['level']}, pred {ex['pred']})")
        for j, m in enumerate(methods, start=1):
            axes[i, j].imshow(ex['img'])
            axes[i, j].imshow(ex['maps'][m], cmap='jet', alpha=0.55)
            axes[i, j].set_title(m)
        for j in range(5):
            axes[i, j].axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'xai_examples.png'), dpi=130)
    print(f'\nreporte: {out_dir}/xai_report.json')
    print(f'figura:  {out_dir}/xai_examples.png')


if __name__ == '__main__':
    main()
