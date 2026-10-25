"""Evalúa el campo de offsets (DAS) de Deform-CAM v2.

DAS_energy: fracción de la energía del mapa de desplazamiento dentro de lesiones.
DAS_ratio: desplazamiento medio dentro / fuera de lesiones.
DAS_MA: ídem sobre microaneurismas.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_xai_faithfulness import (  # noqa: E402
    load_image_mask,
    load_records,
    map_path,
)
from src.xai.faithfulness import bootstrap_ci  # noqa: E402


def das_for_map(m: np.ndarray, mask: np.ndarray) -> dict:
    m = np.asarray(m, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    total = float(m.sum())
    if total <= 0 or mask.sum() == 0:
        return {'energy': float('nan'), 'ratio': float('nan')}
    energy = float(m[mask].sum() / total)
    inside = float(m[mask].mean())
    outside = float(m[~mask].mean()) if (~mask).any() else float('nan')
    ratio = inside / (outside + 1e-12) if np.isfinite(outside) else float('nan')
    return {'energy': energy, 'ratio': ratio}


def main():
    out = ROOT / 'checkpoints/dat_tiny_512/xai_v2'
    records = []
    for ds in ('idrid', 'ddr'):
        records.extend(load_records(ds))
    rows = []
    for rec in records:
        p = map_path(out, rec['dataset'], 'x1_c', rec['name'])
        if not p.exists():
            continue
        m = np.load(p)
        _, mask, per = load_image_mask(rec)
        row = {'dataset': rec['dataset'], 'name': rec['name'],
               'level': rec['level'], 'lesion_frac': float(mask.mean()),
               **das_for_map(m, mask)}
        ma = per.get('MA')
        if ma is not None and ma.any():
            row['ma_frac'] = float(ma.mean())
            row['ma_energy'] = das_for_map(m, ma)['energy']
            row['ma_ratio'] = das_for_map(m, ma)['ratio']
        rows.append(row)
    summary = {}
    for ds in ('idrid', 'ddr'):
        sub = [r for r in rows if r['dataset'] == ds]
        for key in ('energy', 'ratio'):
            summary.setdefault(ds, {})[key] = bootstrap_ci(
                [r[key] for r in sub], n_boot=2000, seed=2026)
        summary[ds]['chance_energy'] = bootstrap_ci(
            [r['lesion_frac'] for r in sub], n_boot=2000, seed=2026)
        summary[ds]['energy_norm'] = bootstrap_ci(
            [r['energy'] / (r['lesion_frac'] + 1e-12) for r in sub],
            n_boot=2000, seed=2026)
        ma = [r for r in sub if np.isfinite(r.get('ma_energy', np.nan))]
        summary[ds]['ma_chance'] = bootstrap_ci(
            [r['ma_frac'] for r in ma], n_boot=2000, seed=2026)
        summary[ds]['ma_energy_norm'] = bootstrap_ci(
            [r['ma_energy'] / (r['ma_frac'] + 1e-12) for r in ma],
            n_boot=2000, seed=2026)
        for key in ('ma_energy', 'ma_ratio'):
            summary[ds][key] = bootstrap_ci(
                [r[key] for r in ma], n_boot=2000, seed=2026)
        rd = [r for r in sub if r.get('level') is not None and r['level'] >= 1]
        summary[ds]['rd_ge_1'] = {
            'n': len(rd),
            'energy': bootstrap_ci([r['energy'] for r in rd], seed=2026),
            'ratio': bootstrap_ci([r['ratio'] for r in rd], seed=2026),
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'x1_das.json').write_text(json.dumps(
        {'summary': summary, 'per_image': rows}, indent=2))
    for ds, s in summary.items():
        print(ds, {k: round(v['mean'], 4) if isinstance(v, dict) and 'mean' in v
                   else v for k, v in s.items() if k != 'rd_ge_1'})
        print('  RD>=1', s['rd_ge_1'])


if __name__ == '__main__':
    main()
