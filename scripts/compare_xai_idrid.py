"""Compara los reportes de explicabilidad de IDRiD: publicados vs etiquetas por contenido.

Escribe un resumen liviano y versionable de `recalc_xai_idrid.py`.
Uso: python scripts/compare_xai_idrid.py --out docs/registro/xai_idrid_recalculo.json
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / 'checkpoints/dat_tiny_512'
M = ['pg', 'epg', 'dice@10', 'deletion_auc', 'insertion_auc', 'road_auc']


def load(d, f):
    return json.loads((B / d / f).read_text())


def ci(v, k='mean'):
    return {x: (round(v[x], 4) if isinstance(v[x], float) else v[x])
            for x in (k, 'lo', 'hi', 'n') if x in v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/registro/xai_idrid_recalculo.json')
    out = {}
    for tag, d in (('publicado', 'xai_v2'), ('recalculado', 'xai_v3_idrid')):
        bis, gt = load(d, 'x0_bis_report.json'), load(d, 'x0_gt_report.json')
        x1, gate = load(d, 'x1_report.json'), load(d, 'x1_gate.json')
        x2 = load(d, 'x2_causal_report.json')['summary']['idrid']
        das = load(d, 'x1_das.json')['summary']['idrid']
        o = {'clasificacion': bis['classification']['idrid']}
        o['x0'] = {s: {m: {k: ci(v[k]) for k in M} for m, v in r.items()}
                   for s, r in bis['summary']['idrid'].items()}
        o['x0_vs_density_cam'] = {
            s: {m: {k: dict(ci(v[k], 'mean_diff'), p_holm=v[k].get('p_holm'))
                    for k in v} for m, v in r.items()}
            for s, r in bis['comparisons']['idrid'].items()}
        o['ranking_tau'] = bis['ranking_stability']['idrid']
        o['gt_menos_pred'] = {
            s: {m: {k: ci(v[k], 'mean_diff') for k in v} for m, v in r.items()}
            for s, r in gt['comparisons_gt_minus_pred']['idrid'].items()}
        o['gt'] = {s: {m: {k: ci(v[k]) for k in ('pg', 'epg')} for m, v in r.items()}
                   for s, r in gt['summary']['idrid'].items()}
        o['x1'] = {m: {k: ci(v[k]) for k in M} for m, v in x1['summary']['idrid'].items()}
        o['x1_gate'] = gate['gate']['idrid']
        o['x1_gate_detalle'] = gate['datasets']['idrid']
        o['x2'] = x2
        o['das'] = {k: ci(v) for k, v in das.items() if 'mean' in v}
        f = 'color_norm_idrid_ddr.json' if d == 'xai_v2' else 'xai_v3_idrid/color_norm.json'
        o['color'] = json.loads((B / f).read_text())['datasets']['idrid']
        out[tag] = o
    p = ROOT / ap.parse_args().out
    p.write_text(json.dumps(out, indent=1))

    f3 = lambda v: f"{v['mean']:.3f}"
    for tag, o in out.items():
        c = o['clasificacion']
        print(f"\n===== {tag}: n={c['n']} acc={c['accuracy']:.3f} qwk={c['qwk']:.3f}")
        for s, r in o['x0'].items():
            for m in ('density_cam', 'gradcam++', 'hirescam', 'ig', 'density'):
                print(f'{s:8s} {m:12s}', ' '.join(f'{k}={f3(r[m][k])}(n{r[m][k]["n"]})' for k in M))
        for s, r in o['x0_vs_density_cam'].items():
            for m, v in r.items():
                print('dif', s, m, {k: (x['mean_diff'], x['lo'], x['hi']) for k, x in v.items()})
        print('tau', o['ranking_tau'])
        for s, r in o['gt_menos_pred'].items():
            print('gt-pred', s, {m: {k: (x['mean_diff'], x['lo'], x['hi'], x['n']) for k, x in v.items()}
                                for m, v in r.items() if m in ('density_cam', 'ig')},
                  'GT', {k: f3(o['gt'][s]['density_cam'][k]) for k in ('pg', 'epg')})
        for m, v in o['x1'].items():
            print('x1', m, ' '.join(f'{k}={f3(v[k])}' for k in M))
        print('gate', o['x1_gate'])
        print('das', {k: v['mean'] for k, v in o['das'].items()})
        print('color', {k: {a: b for a, b in v.items() if a in ('qwk', 'accuracy', 'auc_macro', 'ece')}
                        for k, v in o['color'].items()})


if __name__ == '__main__':
    main()
