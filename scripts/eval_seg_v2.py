"""Evaluacion de segmentacion v2 en validacion (o test, una unica vez).

En val ajusta los umbrales y los guarda; en test los lee de --thresholds.
Guarda los histogramas por imagen para comparar variantes con bootstrap
pareado (--compare) sin volver a correr los modelos.

Uso: python scripts/eval_seg_v2.py --checkpoint checkpoints/<run>/best.pt
     Con varios --checkpoint promedia sus probabilidades (cada uno con su escala); --out-dir obligatorio.
     python scripts/eval_seg_v2.py --compare A/val_hist.npz B/val_hist.npz
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.seg_v2 import LESIONS, load_items, read_image, read_mask  # noqa: E402
from src.models.segmenter import Segmenter  # noqa: E402
from src.seg_metrics import (aupr, bin_of, bin_to_prob, bootstrap, cv_dice,  # noqa: E402
                             dice_at, fit_bins, image_hist, per_image, predict)

TARGET = ('ddr', 'idrid')


def named(v):
    v = [float(x) for x in v]
    return {**{k: round(x, 4) for k, x in zip(LESIONS, v)}, 'media': round(float(np.nanmean(v)), 4)}


def lesion_counts(pred, items, bins):
    """Deteccion por lesion: sensibilidad y falsos positivos por imagen."""
    t = np.zeros((4, 4))  # GT, GT detectadas, predichas, predichas que tocan GT
    el = np.ones((3, 3), 'uint8')
    for it in items:
        p = pred(read_image(it))
        g = read_mask(it)
        for c in range(4):
            b = (bin_of(p[c + 1]) >= int(bins[c])).cpu().numpy().astype('uint8')
            m = (g >> c) & 1
            ng, lg = cv2.connectedComponents(m, connectivity=8)
            nb, lb = cv2.connectedComponents(b, connectivity=8)
            both = (b & m) > 0
            t[c] += [ng - 1, len(np.unique(lg[both])), nb - 1, len(np.unique(lb[both]))]
    return {'sensibilidad': named(t[:, 1] / np.maximum(t[:, 0], 1)),
            'precision': named(t[:, 3] / np.maximum(t[:, 2], 1)),
            'fp_por_imagen': named((t[:, 2] - t[:, 3]) / len(items))}


def compare(a, b):
    A, B = (np.load(x, allow_pickle=False) for x in (a, b))
    assert (A['names'] == B['names']).all()
    s = A['target']
    HA, HB = A['H'][s], B['H'][s]
    r = {}
    for name, f in (('AUPR', lambda H: aupr(H.sum(0))),
                    ('Dice_cv', cv_dice)):
        g = lambda H: np.append(f(H), np.nanmean(f(H)))  # noqa: E731
        d = g(HB) - g(HA)
        if name == 'AUPR':
            lo, hi = bootstrap(lambda i: g(HB[i]) - g(HA[i]), len(HA))
        else:  # umbrales fijos de cada modelo: repetir el k-fold mezclaria copias
            ba, bb = fit_bins(HA), fit_bins(HB)
            h = lambda i: dice_at(HB[i], bb) - dice_at(HA[i], ba)  # noqa: E731
            lo, hi = bootstrap(lambda i: np.append(h(i), h(i).mean()), len(HA))
        r[name] = {k: {'dif': round(float(x), 4), 'ic95': [round(float(l), 4), round(float(u), 4)]}
                   for k, x, l, u in zip(LESIONS + ['media'], d, lo, hi)}
    print(json.dumps({'A': str(a), 'B': str(b), 'n': int(s.sum()), 'B_menos_A': r},
                     indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', nargs='+')
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    ap.add_argument('--thresholds', help='eval_val.json con los umbrales (obligatorio en test)')
    ap.add_argument('--stride', type=int, default=256)
    ap.add_argument('--no-tta', action='store_true')
    ap.add_argument('--out-dir')
    ap.add_argument('--compare', nargs=2)
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    if a.split == 'test' and not a.thresholds:
        raise SystemExit('en test los umbrales vienen de validacion: usar --thresholds')
    if len(a.checkpoint) > 1 and not a.out_dir:
        raise SystemExit('con varios checkpoints, indicar --out-dir')
    M, ep, KW = [], [], []
    for f in a.checkpoint:
        ck = torch.load(f, map_location='cpu', weights_only=False)
        c = ck['config']['model']
        model = Segmenter(encoder=c['encoder'], decoder=c['decoder'], n_classes=5,
                          fpn_channels=c['fpn_channels'], dat_img_size=c.get('dat_img_size', 256))
        model.load_state_dict(ck['model'])
        M.append(model.cuda().eval())
        ep.append(ck['epoch'] + 1)
        KW.append(dict(patch=ck['config']['data']['patch_size'], stride=a.stride, tta=not a.no_tta,
                       size=ck['config']['data'].get('fov_size')))

    def pred(img):  # promedio de probabilidades; con un solo modelo, igual que antes
        return sum(predict(m, img, **k) for m, k in zip(M, KW)) / len(M)

    items = load_items(f'configs/splits/seg_v2_{a.split}.csv')
    s = np.array([i['dataset'] in TARGET for i in items])
    H = np.stack([image_hist(p := pred(read_image(it)),
                             torch.from_numpy(read_mask(it)).to(p.device)).cpu().numpy() for it in items])
    if a.thresholds:
        bins = np.array(json.load(open(a.thresholds))['bins'])
    else:
        bins = fit_bins(H[s])
    one = len(M) == 1
    rep = {'checkpoint': a.checkpoint[0] if one else a.checkpoint, 'epoca': ep[0] if one else ep,
           'split': a.split, **(KW[0] if one else {'por_modelo': KW}),
           'bins': bins.tolist(), 'umbrales': named(bin_to_prob(bins))}
    del rep['umbrales']['media']
    for g, k in (('objetivo', s), ('tjdr_uwf', ~s)):
        if not k.any():
            continue
        h, sel = H[k], [i for i, q in zip(items, k) if q]
        di, fa = per_image(h, bins)
        f = lambda i: aupr(h[i].sum(0))  # noqa: E731
        ci = bootstrap(lambda i: np.append(f(i), np.nanmean(f(i))), len(h))
        rep[g] = {'n': len(h), 'n_con_lesion': (h[:, :, 1].sum(-1) > 0).sum(0).tolist(),
                  'AUPR': named(aupr(h.sum(0))), 'AUPR_media_ic95': ci[:, -1].round(4).tolist(),
                  'Dice_agrupado': named(dice_at(h, bins)),
                  'Dice_por_imagen_con_lesion': named(di),
                  'falsa_alarma_en_imagenes_sin_lesion': named(fa)}
        if g == 'objetivo':  # requiere otra pasada del modelo
            rep[g]['por_lesion'] = lesion_counts(pred, sel, bins)
        if not a.thresholds:
            rep[g]['Dice_agrupado_cv'] = named(cv_dice(h))
    o = Path(a.out_dir) if a.out_dir else Path(a.checkpoint[0]).parent
    o.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(o / f'{a.split}_hist.npz', H=H.astype('int32'), target=s,
                        names=np.array([f"{i['dataset']}/{i['image']}" for i in items]))
    (o / f'eval_{a.split}.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
