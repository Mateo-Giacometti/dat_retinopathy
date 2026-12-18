"""Recalcula la explicabilidad de IDRiD con el grado identificado por contenido.

Hasta el 2026-12-17 `data/splits/idrid_seg.csv` unía por número dos partes de IDRiD que
numeran las fotos por separado. Acá se usan solo las fotos identificadas sin ambigüedad por
`scripts/match_idrid_labels.py` y se corren los evaluadores originales, sin
modificarlos y sin pisar sus reportes.

Qué se recalcula (depende del grado):
  x0      métricas X0: el grado estratifica la muestra de fidelidad y define "correct"
  x1      ablación X1: ídem, y su gate
  bis     X0-bis: clasificación, subconjuntos, por grado, ranking
  oracle  mapas con target = grado verdadero
  post    X2 y DAS: se re-resumen los valores por imagen ya guardados (sin GPU)
  color   C2, normalización de color
Qué no: mapas con target = predicho, sanity y estabilidad (no usan el grado), DDR, y
X3 (no usa el grado y evaluaría el segmentador sobre test).

Uso: python scripts/recalc_xai_idrid.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from src.xai.faithfulness import bootstrap_ci  # noqa: E402

OLD = ROOT / 'checkpoints/dat_tiny_512/xai_v2'
MATCH = ROOT / 'docs/registro/idrid_etiquetas_por_contenido.csv'
LABELS = ROOT / 'configs/splits/idrid_seg_por_contenido.csv'
CKPT = 'checkpoints/dat_tiny_512/best.pt'
STAGES = ['x0', 'x1', 'bis', 'oracle', 'post', 'color']


def write_labels() -> dict[str, int]:
    """Guarda las fotos con un grado único e inequívoco y devuelve {imagen: grado}."""
    d = pd.read_csv(MATCH)
    d = d[d['identificada'].astype(bool) & ~d['grado_ambiguo'].astype(bool)]
    out = pd.DataFrame({'image': d['seg'], 'level': d['grado'].astype(int),
                        'split': d['seg_split']})
    assert out['image'].is_unique and out['level'].between(0, 4).all()
    out.to_csv(LABELS, index=False)
    return dict(zip(out['image'], out['level']))


def run(main, argv: list[str]):
    """Corre el main() de un script original con los argumentos dados."""
    old = sys.argv
    sys.argv = ['x'] + argv
    try:
        main()
    finally:
        sys.argv = old


def epg_corr(rows: list[dict]) -> dict:
    """Misma correlación que eval_xai_causal.py."""
    e = np.array([r['epg'] for r in rows], float)
    d = np.array([r['conditions'].get('ALL', {}).get('delta_pred', np.nan)
                  for r in rows], float)
    ok = np.isfinite(e) & np.isfinite(d)
    if ok.sum() < 3:
        return {'n': int(ok.sum()), 'spearman': None, 'auc_delta_gt_005': None}
    y = (d[ok] > 0.05).astype(int)
    rng = np.random.default_rng(2026)
    boot = [stats.spearmanr(e[ok][i], d[ok][i]).statistic for i in
            rng.integers(0, ok.sum(), size=(2000, ok.sum()))]
    return {'n': int(ok.sum()),
            'spearman': float(stats.spearmanr(e[ok], d[ok]).statistic),
            'spearman_ic95': [float(v) for v in np.nanquantile(boot, [.025, .975])],
            'auc_delta_gt_005': float(roc_auc_score(y, e[ok]))
            if len(set(y)) > 1 else None}


def post(out: Path, lv: dict[str, int]):
    """X2 y DAS: cambia solo a qué subconjunto pertenece cada foto."""
    x2 = [dict(r) for r in json.loads((OLD / 'x2_causal_report.json').read_text())
          ['per_image'] if r['dataset'] == 'idrid' and r['name'] in lv]
    for r in x2:
        r['level_anterior'], r['correct_anterior'] = r['level'], r['correct']
        r['level'] = lv[r['name']]
        r['correct'] = int(r['level'] == r['pred'])
    summary = {}
    for name, rows in {'all': x2, 'correct': [r for r in x2 if r['correct']],
                       'incorrect': [r for r in x2 if not r['correct']],
                       'correct_etiqueta_anterior':
                       [r for r in x2 if r['correct_anterior']]}.items():
        s = {'epg_corr': epg_corr(rows), 'n': len(rows)}
        for c in ('ALL', 'MA', 'HE', 'EX', 'SE', 'random'):
            got = [r['conditions'][c] for r in rows if c in r['conditions']]
            s[c] = {'n': len(got),
                    'delta_pred': bootstrap_ci([g['delta_pred'] for g in got]),
                    'delta_ref': bootstrap_ci([g['delta_ref'] for g in got]),
                    'grade_flip_rate': float(np.mean([g['grade_flip'] for g in got]))
                    if got else None}
        summary[name] = s
    (out / 'x2_causal_report.json').write_text(json.dumps(
        {'meta': {'fuente': 'xai_v2/x2_causal_report.json, sin volver a inferir'},
         'summary': {'idrid': summary}, 'per_image': x2}, indent=2))

    das = [dict(r, level=lv[r['name']]) for r in
           json.loads((OLD / 'x1_das.json').read_text())['per_image']
           if r['dataset'] == 'idrid' and r['name'] in lv]
    s = {k: bootstrap_ci([r.get(k, np.nan) for r in das])
         for k in ('energy', 'ratio', 'ma_energy', 'ma_ratio')}
    s['energy_norm'] = bootstrap_ci([r['energy'] / r['lesion_frac'] for r in das])
    s['ma_energy_norm'] = bootstrap_ci(
        [r['ma_energy'] / r['ma_frac'] for r in das if r.get('ma_frac')])
    (out / 'x1_das.json').write_text(json.dumps(
        {'summary': {'idrid': s}, 'per_image': das}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='checkpoints/dat_tiny_512/xai_v3_idrid')
    ap.add_argument('--stages', default=','.join(STAGES))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--num-images', type=int, default=0, help='prueba rápida')
    ap.add_argument('--steps', type=int, default=25)
    a = ap.parse_args()
    out = (ROOT / a.out).resolve()
    assert out != OLD.resolve(), 'no se pisan los reportes originales'
    out.mkdir(parents=True, exist_ok=True)
    stages = a.stages.split(',')
    assert set(stages) <= set(STAGES), stages

    lv = write_labels()
    print(f'{len(lv)} fotos; grados',
          pd.Series(lv).value_counts().sort_index().to_dict())
    # Los mapas con target = predicho no dependen del grado: se leen los originales.
    link = out / 'maps'
    if not link.exists():
        link.symlink_to(OLD / 'maps')

    import eval_classification_norm as C
    import eval_xai_faithfulness as X0
    import eval_xai_gate as G
    import eval_xai_oracle as O
    import eval_xai_v2 as X1
    import eval_xai_validity as V
    X0.IDRID_CSV = LABELS                      # lo lee load_records en X0, X1 y oracle
    assert {r['name']: r['level'] for r in X0.load_records('idrid')} == lv
    ddr_lv = V.load_labels()[1]
    V.load_labels = lambda: (lv, ddr_lv)
    df = pd.read_csv(LABELS)[['image', 'level']]
    C.dataset_frames = lambda name: (df.head(a.num_images) if a.num_images else df,
                                     ROOT / 'data/processed/idrid_512')

    # Mismos parámetros que docs/XAI_EVALUACION.md §8. ROAD usa 25 fotos de IDRiD:
    # en la corrida original eran 50 repartidas entre IDRiD y DDR.
    common = ['--stage', 'metrics', '--out', str(out), '--datasets', 'idrid',
              '--steps', str(a.steps), '--road-steps', str(a.steps),
              '--road-images', '25', '--bootstrap', '2000',
              '--faith-per-dataset', '50', '--stability-images', '0',
              '--sanity-images', '0', '--device', a.device,
              '--num-images', str(a.num_images)]
    if 'x0' in stages:
        run(X0.main, common)
    if 'x1' in stages:
        run(X1.main, common)
        G.REPORT, G.OUT = out / 'x1_report.json', out / 'x1_gate.json'
        G.main()
        g = json.loads(G.OUT.read_text())      # DDR no se recalculó: no informar un gate
        for k in ('datasets', 'gate'):
            g[k].pop('ddr', None)
        G.OUT.write_text(json.dumps(g, indent=2))
    if 'bis' in stages:
        run(V.main, ['--report', str(out / 'x0_report.json'),
                     '--out', str(out / 'x0_bis_report.json')])
    if 'oracle' in stages:
        run(O.main, ['--out', str(out), '--x0-report', str(out / 'x0_report.json'),
                     '--datasets', 'idrid', '--overwrite', '--device', a.device,
                     '--num-images', str(a.num_images)])
    if 'post' in stages:
        post(out, lv)
    if 'color' in stages:
        run(C.main, ['--num-workers', '2', '--out', str(out / 'color_norm.json'), '--datasets', 'idrid',
                     '--device', a.device])
    print('listo ->', out)


if __name__ == '__main__':
    main()
