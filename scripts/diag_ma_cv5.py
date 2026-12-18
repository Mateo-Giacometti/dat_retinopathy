"""Diagnostico de microaneurismas (MA) del sistema R1+E2 en las fotos no vistas de la CV de 5.

Descriptivo, solo con conteos ya guardados (val_hist.npz y val_froc.npz de seg_v2_mix_cv{k});
no corre modelos, no usa test, no elige nada. Pregunta: de donde sale la AUPR baja de MA
(dataset, fotos, falsos positivos en fotos sin MA, lesiones nunca bien rankeadas).

Uso: python scripts/diag_ma_cv5.py --out docs/registro/diag_ma_cv5.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from froc_seg_v2 import BINS, FPS, sens_at  # noqa: E402
from src.data.seg_v2 import LESIONS  # noqa: E402
from src.seg_metrics import _cum, aupr, dice_curve  # noqa: E402

MA = LESIONS.index('MA')
r4 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)  # noqa: E731


def pr_points(h):
    """h [2, NB] de una lesion -> precision con recall 0.5 y recall con precision 0.5."""
    tp, fp = _cum(h[None])
    tp, fp = tp[0, ::-1].astype(float), fp[0, ::-1].astype(float)
    rec, pre = tp / max(tp[-1], 1), tp / np.maximum(tp + fp, 1)
    p_at = pre[np.searchsorted(rec, 0.5)] if rec[-1] >= 0.5 else np.nan
    ok = rec[pre >= 0.5]
    return r4(p_at), r4(ok.max() if len(ok) else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pat', default='seg_v2_mix_cv{}')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    Zh = [np.load(ROOT / 'checkpoints' / a.pat.format(k) / 'val_hist.npz') for k in range(5)]
    Zf = [np.load(ROOT / 'checkpoints' / a.pat.format(k) / 'val_froc.npz') for k in range(5)]
    names = np.concatenate([z['names'] for z in Zh])
    H = np.concatenate([z['H'] for z in Zh]).astype('int64')   # [N, 4, 2(neg,pos), NB]
    ds = np.array([n.split('/')[0] for n in names])
    obj = np.isin(ds, ('ddr', 'idrid'))
    fn = np.concatenate([z['names'] for z in Zf])
    n, det, fp = (np.concatenate([z[k] for z in Zf]) for k in ('n', 'det', 'fp'))
    fds = np.array([x.split('/')[0] for x in fn])
    assert set(fn) == set(names[obj])

    rep = {'fuente': a.pat, 'nota': 'descriptivo; CV de 5, fotos no vistas, sin test'}
    # 1. AUPR agrupada y puntos de la curva PR, por dataset y lesion
    rep['aupr'] = {}
    for g, s in (('objetivo', obj), ('ddr', ds == 'ddr'), ('idrid', ds == 'idrid')):
        h = H[s].sum(0)
        rep['aupr'][g] = {'n_fotos': int(s.sum()),
                          **{L: r4(v) for L, v in zip(LESIONS, aupr(h))},
                          'MA_prec_con_rec_0.5, MA_rec_con_prec_0.5': pr_points(h[MA])}
    # 2. Peso de cada dataset en los pixeles MA y AUPR por foto
    pos = H[:, MA, 1].sum(-1)
    rep['ma_pixeles'] = {}
    for g in ('ddr', 'idrid'):
        s = obj & (ds == g)
        ap_img = np.array([aupr(H[i, MA][None])[0] for i in np.flatnonzero(s & (pos > 0))])
        rep['ma_pixeles'][g] = {
            'fotos': int(s.sum()), 'fotos_con_MA': int((s & (pos > 0)).sum()),
            'pixeles_MA_por_foto_con_MA_mediana': r4(np.median(pos[s & (pos > 0)])),
            'fraccion_de_todos_los_pixeles_MA': r4(pos[s].sum() / pos[obj].sum()),
            'AUPR_por_foto_p25_p50_p75': [r4(x) for x in np.percentile(ap_img, (25, 50, 75))]}
    # 3. Falsos positivos al umbral de Dice agrupado maximo (fijado aca, solo para describir)
    hb = H[obj, MA]
    t = int(dice_curve(hb.sum(0)[None])[0].argmax())
    fpx = hb[:, 0, t:].sum(-1)
    tpx = hb[:, 1, t:].sum(-1)
    sin = pos[obj] == 0
    rep['ma_umbral_dice_max'] = {
        'bin': t, 'precision_px': r4(tpx.sum() / max(tpx.sum() + fpx.sum(), 1)),
        'recall_px': r4(tpx.sum() / max(pos[obj].sum(), 1)),
        'fraccion_FP_en_fotos_sin_MA': r4(fpx[sin].sum() / max(fpx.sum(), 1)),
        'fotos_sin_MA': int(sin.sum()),
        'fraccion_FP_en_el_10pct_de_fotos_con_mas_FP': r4(np.sort(fpx)[::-1][:max(1, len(fpx) // 10)].sum()
                                                          / max(fpx.sum(), 1)),
        'top10pct_fotos_FP_por_dataset': {g: int((ds[obj][np.argsort(fpx)[::-1][:max(1, len(fpx) // 10)]] == g).sum())
                                          for g in ('ddr', 'idrid')},
        'FP_por_dataset': {g: r4(fpx[ds[obj] == g].sum() / max(fpx.sum(), 1)) for g in ('ddr', 'idrid')}}
    # 4. FROC por lesion y dataset; MA: lesiones vistas a 8 FP/foto, por cantidad de MA en la foto
    rep['froc'] = {}
    for g, s in (('objetivo', np.ones(len(fn), bool)), ('ddr', fds == 'ddr'), ('idrid', fds == 'idrid')):
        r = sens_at(n[s], det[s], fp[s])
        rep['froc'][g] = {'n_lesiones': dict(zip(LESIONS, n[s].sum(0).tolist())),
                          **{f'{f}FP': dict(zip(LESIONS + ['media'], [r4(x) for x in r[:, j]]))
                             for j, f in enumerate(FPS)}}
    x = np.maximum.accumulate(fp[:, MA].mean(0)[::-1])[::-1]   # FP medios por umbral (no creciente)
    k8 = int(np.flatnonzero(x <= 8)[0])                          # umbral mas bajo con <= 8 FP/foto
    vista = det[:, MA, k8]
    grupos = {'1-5': (1, 5), '6-20': (6, 20), '21+': (21, 10 ** 9)}
    rep['ma_8fp_por_carga'] = {
        'bin': int(BINS[k8]),
        **{f'{g}_MA_en_la_foto': {'fotos': int(((n[:, MA] >= lo) & (n[:, MA] <= hi)).sum()),
                                  'sens': r4(vista[(n[:, MA] >= lo) & (n[:, MA] <= hi)].sum()
                                             / max(n[(n[:, MA] >= lo) & (n[:, MA] <= hi), MA].sum(), 1))}
           for g, (lo, hi) in grupos.items()},
        'nunca_vistas_ni_al_umbral_mas_bajo': {g: r4(1 - det[q, MA, 0].sum() / n[q, MA].sum()) for g, q in
                                               (('objetivo', fds != ''), ('ddr', fds == 'ddr'),
                                                ('idrid', fds == 'idrid'))}}
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
