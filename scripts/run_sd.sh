#!/usr/bin/env bash
# SD: el DAT del clasificador como encoder del segmentador (ver BITACORA_SEG_V2.md, "SD").
# 1) piloto de tasa de aprendizaje en el split original (1e-4 y 3e-4, epoca fija 10, eval en val);
# 2) elige la de mayor AUPR media DDR+IDRiD en val (empate: 1e-4) y escribe configs/seg_v2_sd.yaml;
# 3) CV de 5 particiones y comparacion contra E2. Reanudable. No usa test.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/dat-ret/bin/python}
export PYTHONUNBUFFERED=1

for lr in 1e4 3e4; do
  o=checkpoints/seg_v2_sdp_lr${lr}_s42
  mkdir -p "$o"
  [ -f "$o/codigo.tgz" ] || tar czf "$o/codigo.tgz" --exclude=__pycache__ src scripts configs tests
  [ -f "$o/final.pt" ] || $PY scripts/train_seg_v2.py --config "configs/seg_v2_sdp_lr${lr}.yaml" >> "$o/train.log" 2>&1
  rm -f "$o/last.pt"
  [ -f "$o/eval_val.json" ] || $PY scripts/eval_seg_v2.py --checkpoint "$o/final.pt" > "$o/eval.log" 2>&1
  echo "listo: piloto lr ${lr} $(date +%H:%M)"
done

[ -f configs/seg_v2_sd.yaml ] || $PY - <<'EOF'
import json
from pathlib import Path
v = {lr: json.load(open(f'checkpoints/seg_v2_sdp_lr{lr}_s42/eval_val.json'))['objetivo']['AUPR']
     for lr in ('1e4', '3e4')}
elegida = '3e4' if v['3e4']['media'] > v['1e4']['media'] else '1e4'
Path('docs/registro/sd_piloto.json').write_text(json.dumps(
    {'regla': 'mayor AUPR media DDR+IDRiD en seg_v2_val (65 fotos), final.pt epoca 10; empate: 1e-4',
     'AUPR_val': v, 'elegida': elegida}, indent=1))
txt = Path(f'configs/seg_v2_sdp_lr{elegida}.yaml').read_text()
txt = txt.replace(f'run_name: seg_v2_sdp_lr{elegida}', 'run_name: seg_v2_sd')
txt = '\n'.join(l for l in txt.splitlines() if not l.strip().startswith(('stop_epoch:', 'sin_val:')))
cab = (f'# SD para la CV de 5 (BITACORA_SEG_V2.md, "SD"). Generado por scripts/run_sd.sh a partir de\n'
       f'# configs/seg_v2_sdp_lr{elegida}.yaml, la tasa elegida por el piloto (docs/registro/sd_piloto.json).\n')
Path('configs/seg_v2_sd.yaml').write_text(cab + '\n'.join(l for l in txt.splitlines() if not l.startswith('#')) + '\n')
print('tasa elegida', elegida, {k: x['media'] for k, x in v.items()})
EOF
echo "listo: eleccion de tasa $(date +%H:%M)"

for k in 0 1 2 3 4; do
  o=checkpoints/seg_v2_sd_cv${k}_s42
  mkdir -p "$o"
  [ -f "$o/codigo.tgz" ] || tar czf "$o/codigo.tgz" --exclude=__pycache__ src scripts configs tests
  [ -f "$o/final.pt" ] || $PY scripts/train_seg_v2.py --config configs/seg_v2_sd.yaml --fold "$k" >> "$o/train.log" 2>&1
  rm -f "$o/last.pt"
  [ -f "$o/val_hist.npz" ] || $PY scripts/ens_seg_v2.py --peso final.pt --csv "configs/splits/cv5/fold${k}_val.csv" \
    --comb "seg_v2_sd_cv${k}_s42=seg_v2_sd_cv${k}_s42" > "$o/eval.log" 2>&1
  [ -f "$o/val_froc.npz" ] || $PY -c "
import sys; sys.path.insert(0, 'scripts'); from froc_ens_seg_v2 import counts
r = 'seg_v2_sd_cv${k}_s42'; counts({r: [r]}, 'configs/splits/cv5/fold${k}_val.csv', 'final.pt')" > "$o/froc.log" 2>&1
  echo "listo: particion $k $(date +%H:%M)"
done
$PY scripts/compare_cv5_variante.py --ref 'seg_v2_e2_cv{}_s42' --var 'seg_v2_sd_cv{}_s42' --froc \
  --out docs/registro/cv5_SD_vs_E2.json > checkpoints/seg_v2_sd_cv0_s42/compare.log 2>&1
echo "listo: comparacion $(date +%H:%M)"
