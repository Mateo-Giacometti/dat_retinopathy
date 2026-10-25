"""X0-bis: validez del benchmark XAI y análisis por subconjuntos/grado.

Lee `x0_report.json` (mapas con target=clase predicha) y calcula:
  - accuracy/QWK/confusión por dataset;
  - métricas X0 en all / RD>=1 / correctos;
  - métricas por grado verdadero;
  - comparaciones pareadas vs density_cam;
  - estabilidad de ranking entre subconjuntos.

No genera mapas ni modifica el modelo. Uso:
    python scripts/eval_xai_validity.py --report checkpoints/dat_tiny_512/xai_v2/x0_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from src.xai.faithfulness import bootstrap_ci, paired_bootstrap_diff  # noqa: E402

METHODS = ['density', 'density_cam', 'gradcam++', 'hirescam', 'ig',
           'random', 'center']
PRIMARY = ['density', 'density_cam', 'gradcam++', 'hirescam', 'ig']
LOC_METRICS = ['pg', 'epg', 'dice@10', 'coverage@10']
FID_METRICS = ['deletion_auc', 'insertion_auc', 'road_auc', 'aopc']
METRIC_DIR = {
    'pg': 'higher', 'epg': 'higher', 'dice@10': 'higher',
    'coverage@10': 'higher', 'deletion_auc': 'lower',
    'insertion_auc': 'higher', 'road_auc': 'lower', 'aopc': 'higher',
}
SUBSET_DEFS = {
    'idrid': {
        'all': lambda r: True,
        'rd_ge_1': lambda r: r['level'] >= 1,
        'correct': lambda r: bool(r['correct']),
    },
    'ddr': {
        'all': lambda r: True,
        'rd_ge_1': lambda r: r['level'] >= 1,
        'correct': lambda r: bool(r['correct']),
    },
}


def load_labels():
    idrid = pd.read_csv(ROOT / 'data/splits/idrid_seg.csv').dropna(
        subset=['level'])
    idrid_lv = {str(r['image']): int(r['level']) for _, r in idrid.iterrows()}
    ddr = pd.read_csv(ROOT / 'data/ddr/DR_grading.csv')
    ddr['name'] = ddr['id_code'].astype(str).str.replace(
        r'\.jpg$', '', regex=True)
    ddr_lv = {str(r['name']): int(r['diagnosis']) for _, r in ddr.iterrows()}
    return idrid_lv, ddr_lv


def load_rows(report: dict, idrid_lv: dict, ddr_lv: dict):
    rows = defaultdict(list)
    for key, row in report['per_image'].items():
        ds, method, name = key.split('/', 2)
        if ds == 'idrid':
            level = idrid_lv.get(name)
        elif ds == 'ddr':
            level = ddr_lv.get(name)
        else:
            level = None
        if level is None:
            continue
        pred = int(row['pred'])
        rec = dict(row)
        rec.update({'dataset': ds, 'method': method, 'name': name,
                    'level': int(level), 'pred': pred,
                    'correct': int(pred == level)})
        rows[ds].append(rec)
    return rows


def subset_rows(rows, subset):
    return [r for r in rows if subset(r)]


def summarize(rows, subsets, n_boot, seed):
    out = {}
    for ds, defs in SUBSET_DEFS.items():
        out[ds] = {}
        for sname, fn in defs.items():
            sub = subset_rows(rows[ds], fn)
            out[ds][sname] = {}
            for method in METHODS:
                mrows = [r for r in sub if r['method'] == method]
                if not mrows:
                    continue
                out[ds][sname][method] = {}
                for metric in LOC_METRICS + FID_METRICS:
                    vals = [r.get(metric, np.nan) for r in mrows]
                    out[ds][sname][method][metric] = bootstrap_ci(
                        vals, n_boot=n_boot, seed=seed)
    return out


def holm(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, ps[i] * (m - rank))
        adj = max(adj, prev)
        out[i] = adj
        prev = adj
    return out


def comparisons(rows, subsets, n_boot, seed):
    out = {}
    for ds, defs in SUBSET_DEFS.items():
        out[ds] = {}
        for sname, fn in defs.items():
            sub = subset_rows(rows[ds], fn)
            ref = {r['name']: r for r in sub if r['method'] == 'density_cam'}
            out[ds][sname] = {}
            for method in PRIMARY:
                if method == 'density_cam':
                    continue
                mrows = {r['name']: r for r in sub if r['method'] == method}
                names = sorted(set(ref) & set(mrows))
                if not names:
                    continue
                out[ds][sname][method] = {}
                for metric in ['epg', 'deletion_auc', 'insertion_auc', 'road_auc']:
                    a = [mrows[n].get(metric, np.nan) for n in names]
                    b = [ref[n].get(metric, np.nan) for n in names]
                    out[ds][sname][method][metric] = paired_bootstrap_diff(
                        a, b, n_boot=n_boot, seed=seed)
    for ds in out:
        for sname in out[ds]:
            for metric in ['epg', 'deletion_auc', 'insertion_auc', 'road_auc']:
                methods = [m for m in out[ds][sname]
                           if metric in out[ds][sname][m]]
                ps = [out[ds][sname][m][metric]['p_two_sided']
                      for m in methods]
                adj = holm(ps) if ps else []
                for m, a in zip(methods, adj):
                    out[ds][sname][m][metric]['p_holm'] = float(a)
    return out


def classification(rows):
    out = {}
    for ds in ('idrid', 'ddr'):
        base = {r['name']: r for r in rows[ds]
                if r['method'] == 'density_cam'}
        y = [r['level'] for r in base.values()]
        p = [r['pred'] for r in base.values()]
        if not y:
            continue
        cm = confusion_matrix(y, p, labels=list(range(5)))
        per_grade = {}
        for g in range(5):
            idx = [i for i, v in enumerate(y) if v == g]
            if not idx:
                per_grade[str(g)] = {'n': 0}
                continue
            preds = [p[i] for i in idx]
            counts = pd.Series(preds).value_counts().sort_index()
            per_grade[str(g)] = {
                'n': len(idx),
                'recall': float(np.mean([int(p[i] == g) for i in idx])),
                'pred_dominant': int(counts.index[0]),
                'pred_dominant_n': int(counts.iloc[0]),
            }
        out[ds] = {
            'n': len(y),
            'accuracy': float(accuracy_score(y, p)),
            'qwk': float(cohen_kappa_score(y, p, weights='quadratic')),
            'confusion': cm.tolist(),
            'per_grade': per_grade,
        }
    return out


def per_grade_metrics(rows, n_boot, seed):
    out = {}
    for ds in ('idrid', 'ddr'):
        by_grade = defaultdict(list)
        for r in rows[ds]:
            by_grade[r['level']].append(r)
        out[ds] = {}
        for g, gr in sorted(by_grade.items()):
            out[ds][str(g)] = {'n': len({r['name'] for r in gr}),
                               'methods': {}}
            for method in PRIMARY:
                mrows = [r for r in gr if r['method'] == method]
                if not mrows:
                    continue
                out[ds][str(g)]['methods'][method] = {}
                for metric in LOC_METRICS:
                    vals = [r.get(metric, np.nan) for r in mrows]
                    out[ds][str(g)]['methods'][method][metric] = \
                        bootstrap_ci(vals, n_boot=n_boot, seed=seed)
    return out


def ranking(summary):
    out = {}
    for ds in summary:
        out[ds] = {}
        for sname in summary[ds]:
            out[ds][sname] = {}
            for metric, direction in METRIC_DIR.items():
                vals = []
                for method in PRIMARY:
                    v = summary[ds][sname].get(method, {}).get(metric, {})
                    if v.get('n', 0) > 0 and np.isfinite(v.get('mean', np.nan)):
                        vals.append((method, v['mean']))
                if not vals:
                    continue
                vals.sort(key=lambda x: x[1], reverse=(direction == 'higher'))
                out[ds][sname][metric] = [m for m, _ in vals]
    return out


def ranking_stability(ranks):
    out = {}
    for ds, subsets in ranks.items():
        out[ds] = {}
        names = list(subsets)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                for metric in METRIC_DIR:
                    ra = subsets[a].get(metric)
                    rb = subsets[b].get(metric)
                    if not ra or not rb:
                        continue
                    common = [m for m in ra if m in rb]
                    if len(common) < 3:
                        continue
                    pa = [ra.index(m) for m in common]
                    pb = [rb.index(m) for m in common]
                    tau = stats.kendalltau(pa, pb).statistic
                    out[ds].setdefault(f'{a}_vs_{b}', {})[metric] = float(tau)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', default='checkpoints/dat_tiny_512/xai_v2/x0_report.json')
    ap.add_argument('--out', default='checkpoints/dat_tiny_512/xai_v2/x0_bis_report.json')
    ap.add_argument('--bootstrap', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()

    report_path = ROOT / args.report if not Path(args.report).is_absolute() else Path(args.report)
    out_path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    report = json.load(open(report_path))
    idrid_lv, ddr_lv = load_labels()
    rows = load_rows(report, idrid_lv, ddr_lv)
    summary = summarize(rows, SUBSET_DEFS, args.bootstrap, args.seed)
    comps = comparisons(rows, SUBSET_DEFS, args.bootstrap, args.seed)
    cls = classification(rows)
    grades = per_grade_metrics(rows, args.bootstrap, args.seed)
    ranks = ranking(summary)
    stability = ranking_stability(ranks)
    out = {
        'meta': {
            'source_report': str(report_path.relative_to(ROOT)),
            'bootstrap': args.bootstrap,
            'seed': args.seed,
            'subsets': {ds: list(defs) for ds, defs in SUBSET_DEFS.items()},
            'methods': METHODS,
            'primary_methods': PRIMARY,
        },
        'classification': cls,
        'summary': summary,
        'comparisons': comps,
        'per_grade': grades,
        'ranking': ranks,
        'ranking_stability': stability,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f'reporte -> {out_path}')
    for ds in ('idrid', 'ddr'):
        print(f"\n== {ds} classification: {json.dumps(cls.get(ds, {}).get('accuracy'))} "
              f"QWK={cls.get(ds, {}).get('qwk')}")
        for sname in SUBSET_DEFS[ds]:
            m = summary[ds][sname].get('density_cam', {})
            print(f"  {sname:8s} n_pg={m.get('pg', {}).get('n', 0):3d} "
                  f"PG={m.get('pg', {}).get('mean', float('nan')):.3f} "
                  f"EPG={m.get('epg', {}).get('mean', float('nan')):.3f} "
                  f"Del={m.get('deletion_auc', {}).get('mean', float('nan')):.3f} "
                  f"Ins={m.get('insertion_auc', {}).get('mean', float('nan')):.3f} "
                  f"ROAD={m.get('road_auc', {}).get('mean', float('nan')):.3f}")


if __name__ == '__main__':
    main()
