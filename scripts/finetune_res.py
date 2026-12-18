"""C768: continua el entrenamiento del clasificador a otra resolucion, desde best.pt.

Receta fija para todas las resoluciones (BITACORA_CLASIFICACION.md, seccion 4): 3 epocas,
tasa 5e-5 con coseno, focal, mismos aumentos, lote efectivo 32. Guarda la ultima epoca,
sin mirar val. Reanudable: guarda cada 250 pasos.

Uso: python scripts/finetune_res.py --size 768 --micro 2 --img-dir data/processed/eyepacs_768 --name cls_c768_s42
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import DRDataset  # noqa: E402
from src.data.transforms import get_train_transforms  # noqa: E402
from src.models import build_model  # noqa: E402
from src.models.losses import FocalLoss  # noqa: E402
from src.utils import set_seed  # noqa: E402

EPOCHS, LR, LOTE = 3, 5e-5, 32


def save(o, p):
    torch.save(o, f'{p}.tmp')
    os.replace(f'{p}.tmp', p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, required=True)
    ap.add_argument('--micro', type=int, required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--init', default='checkpoints/dat_tiny_512/best.pt')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--prueba', type=int, help='solo cronometrar N micro-lotes')
    a = ap.parse_args()
    out = ROOT / 'checkpoints' / a.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'final.pt').exists():
        raise SystemExit(f'{out} ya termino')
    set_seed(a.seed)
    ck = torch.load(a.init, map_location='cpu', weights_only=False)
    cfg = ck['config']
    cfg['model'] = {**cfg['model'], 'img_size': a.size, 'pretrained': None}
    cfg['data'] = {**cfg['data'], 'img_size': a.size, 'img_dir': a.img_dir}
    cfg['finetune'] = {'init': a.init, 'epochs': EPOCHS, 'lr': LR, 'lote': LOTE, 'micro': a.micro, 'seed': a.seed}
    m = build_model(cfg['model'])
    sd = {k.removeprefix('backbone.'): v for k, v in ck['model'].items()}
    m.backbone.load_pretrained(sd)  # interpola las tablas de posicion
    for k, v in m.backbone.named_parameters():
        if k in sd and v.shape == sd[k].shape:
            assert torch.equal(v.data, sd[k]), k
    m.cuda().train()
    head = [p for n, p in m.named_parameters() if 'cls_head' in n]
    body = [p for n, p in m.named_parameters() if 'cls_head' not in n]
    assert head
    opt = torch.optim.AdamW([{'params': body}, {'params': head}], lr=LR, weight_decay=1e-4)
    crit = FocalLoss(gamma=2.0)
    ds = DRDataset(cfg['data']['train_csv'], a.img_dir, transform=get_train_transforms(a.size))
    acc = LOTE // a.micro
    por_ep = len(ds) // LOTE  # pasos de optimizador
    total = por_ep * EPOCHS
    warm = por_ep // 10
    lr = lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm)))  # noqa: E731
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr)
    step = 0
    if (out / 'last.pt').exists():
        c = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        m.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['sch'])
        step = c['step']
    with open(out / 'manifest.jsonl', 'a') as f:
        f.write(json.dumps({'inicio': time.strftime('%F %T'), 'paso': step, 'config': cfg}) + '\n')
    print(f'{a.name}: {len(ds)} fotos | {total} pasos | desde {step}', flush=True)
    t0, s0, tot = time.time(), step, 0.0
    for ep in range(step // por_ep, EPOCHS):
        orden = torch.randperm(len(ds), generator=torch.Generator().manual_seed(a.seed * 1000 + ep))
        orden = orden[(step - ep * por_ep) * LOTE:por_ep * LOTE].tolist()
        dl = DataLoader(Subset(ds, orden), batch_size=a.micro, num_workers=a.workers, pin_memory=True)
        for i, (x, y) in enumerate(dl):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = crit(m(x.cuda(non_blocking=True)), y.cuda(non_blocking=True)) / acc
            loss.backward()
            tot += loss.item()
            if a.prueba and i + 1 == a.prueba:
                print(f'{(time.time() - t0) / a.prueba / a.micro * len(ds) / 60:.1f} min/epoca | '
                      f'VRAM {torch.cuda.max_memory_reserved() / 2**30:.2f} GB')
                return
            if (i + 1) % acc == 0:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); sch.step()
                step += 1
                if step % 50 == 0:
                    if not math.isfinite(tot):
                        raise RuntimeError('perdida no finita')
                    print(f'paso {step}/{total} | loss {tot / 50:.4f} | faltan '
                          f'{(time.time() - t0) / (step - s0) * (total - step) / 60:.0f} min', flush=True)
                    tot = 0.0
                if step % 250 == 0 and step < total:
                    save({'model': m.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(), 'step': step}, out / 'last.pt')
    save({'model': m.state_dict(), 'config': cfg, 'epoch': EPOCHS - 1}, out / 'final.pt')
    (out / 'last.pt').unlink(missing_ok=True)
    print('fin')


if __name__ == '__main__':
    main()
