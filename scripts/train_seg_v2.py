"""Entrenamiento de segmentacion v2 (ver docs/BITACORA_SEG_V2.md).

Elige la mejor epoca por AUPR media de las 4 lesiones en la validacion DDR +
IDRiD, prediciendo la imagen completa. Guarda last.pt en cada epoca: si se
corta, el mismo comando retoma donde quedo.

Uso: python scripts/train_seg_v2.py --config configs/seg_v2_ref.yaml [--seed 42]
"""
import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.seg_v2 import LESIONS, PatchDatasetV2, load_items  # noqa: E402
from src.models.losses import FocalDiceLoss  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402
from src.seg_metrics import aupr, collect, cv_dice  # noqa: E402

TARGET = ('ddr', 'idrid')  # mismo dominio que el test fijo


def save(obj, path):
    torch.save(obj, f'{path}.tmp')  # un corte a mitad de guardado no rompe el anterior
    os.replace(f'{path}.tmp', path)


def git(*a):
    return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--fold', type=int, help='particion de la validacion cruzada (cv5): epoca fija 10, sin val')
    ap.add_argument('--smoke', action='store_true', help='2 epocas con pocas imagenes')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    seed = cfg['seed'] if a.seed is None else a.seed
    cfg['seed'] = seed
    d, m, t = cfg['data'], cfg['model'], cfg['train']
    if a.fold is not None:
        cfg['run_name'] += f'_cv{a.fold}'
        d['train_csv'], d['val_csv'] = (f'configs/splits/cv5/fold{a.fold}_{s}.csv' for s in ('train', 'val'))
        t['stop_epoch'], t['sin_val'] = 10, True
    out = ROOT / 'checkpoints' / (f"{cfg['run_name']}_s{seed}" + ('_smoke' if a.smoke else ''))
    out.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    train = load_items(d['train_csv'], d.get('datasets'))
    val = load_items(d['val_csv'], d.get('datasets'))
    if a.smoke:
        train, val, t['epochs'] = train[::30], val[::12], 2
    target = np.array([i['dataset'] in TARGET for i in val])
    ds = PatchDatasetV2(train, d['patch_size'], d['patches_per_image'],
                        d['lesion_prob'], seed, d.get('scale_aug'), d.get('fov_size'),
                        d.get('elastic'))
    model = Segmenter(encoder=m['encoder'], decoder=m['decoder'], n_classes=5,
                      fpn_channels=m['fpn_channels'], dat_pretrained=m.get('dat_pretrained'),
                      dat_img_size=m.get('dat_img_size', 256)).cuda()
    if m['encoder'] == 'dat_tiny':
        print(f"DAT: {model.encoder.n_loaded} pesos cargados de {m.get('dat_pretrained')}", flush=True)
    crit = FocalDiceLoss(gamma=t['focal_gamma'], dice_weight=t['dice_weight'],
                         focal_weight=t['focal_weight'], n_classes=5,
                         skip_absent=t.get('dice_skip_absent', False))
    opt = torch.optim.AdamW(model.parameters(), lr=t['lr'], weight_decay=t['weight_decay'])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t['epochs'])

    # promedio movil de los pesos (y de BatchNorm): es el modelo que se evalua
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(t['ema_decay']),
                        use_buffers=True) if t.get('ema_decay') else None
    ev = ema.module if ema else model

    start, best, bad = 0, -1.0, 0
    if (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        if ck['config'] != cfg:
            raise SystemExit(f'{out} tiene una corrida con otra configuracion')
        model.load_state_dict(ck['model'])
        if ema:
            ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        sch.load_state_dict(ck['sch'])
        torch.set_rng_state(ck['rng'])
        torch.cuda.set_rng_state(ck['rng_cuda'])
        start, best, bad = ck['epoch'] + 1, ck['best'], ck['bad']
        print(f'retomando desde la epoca {start + 1}')
    with open(out / 'manifest.jsonl', 'a') as f:
        f.write(json.dumps({
            'inicio': time.strftime('%Y-%m-%d %H:%M:%S'), 'desde_epoca': start + 1,
            'git': git('rev-parse', 'HEAD'), 'cambios_sin_commit': git('status', '--short'),
            'config': cfg, 'n_train': len(train), 'n_val': len(val),
            'n_val_objetivo': int(target.sum()), 'torch': torch.__version__,
            'gpu': torch.cuda.get_device_name(0), 'python': platform.python_version()},
            ensure_ascii=False) + '\n')
    print(f'{out.name}: train {len(train)} | val {len(val)} (objetivo {target.sum()})', flush=True)

    for ep in range(start, t['epochs']):
        if bad >= t['early_stop_patience']:
            break
        t0 = time.time()
        ds.set_epoch(ep)
        dl = DataLoader(ds, batch_size=t['batch_size'], shuffle=True, drop_last=True,
                        num_workers=d['num_workers'], pin_memory=True,
                        generator=torch.Generator().manual_seed(seed * 1000 + ep))
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t['grad_clip'])
            opt.step()
            if ema:
                ema.update_parameters(model)
            tot += loss.item()
        sch.step()
        if not np.isfinite(tot):
            raise RuntimeError(f'perdida no finita en la epoca {ep + 1}')
        t1 = time.time()
        if t.get('sin_val'):  # epoca fija: no se mira la particion que se va a evaluar
            print(f'epoca {ep + 1} | loss {tot / len(dl):.5f} | min_train {(t1 - t0) / 60:.2f}', flush=True)
            fin = ep + 1 == t['stop_epoch']
            if fin:
                save({'model': ev.state_dict(), 'config': cfg, 'epoch': ep}, out / 'final.pt')
            save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(),
                  'rng': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state(),
                  'ema': ema.state_dict() if ema else None,
                  'config': cfg, 'epoch': ep, 'best': best, 'bad': bad}, out / 'last.pt')
            if fin:
                return
            continue
        H = collect(ev, val, patch=d['patch_size'], stride=t['val_stride'],
                    size=d.get('fov_size'))
        ap_t, ap_all, di = aupr(H[target].sum(0)), aupr(H.sum(0)), cv_dice(H[target])
        score = float(np.nanmean(ap_t))
        bad = 0 if score > best else bad + 1
        best = max(best, score)
        row = {'epoca': ep + 1, 'loss': tot / len(dl), 'mAUPR': score,
               **{f'AUPR_{l}': v for l, v in zip(LESIONS, ap_t)},
               'mDice_cv': di.mean(), **{f'Dice_{l}': v for l, v in zip(LESIONS, di)},
               'mAUPR_todo_val': np.nanmean(ap_all), 'mejor': int(bad == 0),
               'min_train': (t1 - t0) / 60, 'min_val': (time.time() - t1) / 60}
        new = not (out / 'metrics.csv').exists()
        with open(out / 'metrics.csv', 'a', newline='') as f:
            w = csv.DictWriter(f, row.keys())
            if new:
                w.writeheader()
            w.writerow({k: round(float(v), 5) for k, v in row.items()})
        if bad == 0:
            save({'model': ev.state_dict(), 'config': cfg, 'epoch': ep, 'mAUPR': score},
                 out / 'best.pt')
        save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(),
              'rng': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state(),
              'ema': ema.state_dict() if ema else None,
              'config': cfg, 'epoch': ep, 'best': best, 'bad': bad}, out / 'last.pt')
        print(' | '.join(f'{k} {float(v):.4g}' for k, v in row.items()), flush=True)
    print(f'fin: mejor mAUPR {best:.4f} -> {out}/best.pt')


if __name__ == '__main__':
    main()
