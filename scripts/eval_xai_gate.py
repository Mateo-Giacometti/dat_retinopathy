"""Aplica el gate pre-registrado de X1 sobre x1_report.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'checkpoints/dat_tiny_512/xai_v2/x1_report.json'
OUT = ROOT / 'checkpoints/dat_tiny_512/xai_v2/x1_gate.json'
PRIMARY = ['epg', 'deletion_auc', 'insertion_auc', 'road_auc']
FAVORABLE = {
    'epg': lambda d: d['lo'] > 0,
    'insertion_auc': lambda d: d['lo'] > 0,
    'deletion_auc': lambda d: d['hi'] < 0,
    'road_auc': lambda d: d['hi'] < 0,
}


def main():
    d = json.load(open(REPORT))
    out = {'reference': 'x1_0', 'datasets': {}, 'gate': {}}
    for ds in ('idrid', 'ddr'):
        out['datasets'][ds] = {}
        for variant, metrics in d['comparisons'].get(ds, {}).items():
            if variant == 'x1_0':
                continue
            rows = {}
            improved = 0
            for metric in PRIMARY:
                if metric not in metrics:
                    rows[metric] = {'available': False}
                    continue
                m = metrics[metric]
                ok = bool(FAVORABLE[metric](m))
                improved += int(ok)
                rows[metric] = {'mean_diff': m['mean_diff'], 'lo': m['lo'],
                                'hi': m['hi'], 'improved': ok}
            pg_drop = d['summary'][ds]['x1_0']['pg']['mean'] - \
                d['summary'][ds][variant]['pg']['mean']
            rows['pg_drop'] = pg_drop
            rows['n_primary_improved'] = improved
            out['datasets'][ds][variant] = rows
    gate = {}
    for ds in ('idrid', 'ddr'):
        r = out['datasets'][ds].get('x1_c_full', {})
        gate[ds] = {
            'n_primary_improved': r.get('n_primary_improved', 0),
            'pg_drop': r.get('pg_drop'),
            'pass': bool(r.get('n_primary_improved', 0) >= 2 and
                         r.get('pg_drop', 1) <= 0.03),
        }
    out['gate'] = gate
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
