#!/usr/bin/env bash
# EL: E2 + deformacion elastica, CV de 5 particiones contra E2 (ver BITACORA_SEG_V2.md, "EL").
# Reanudable: repetir el comando saltea lo terminado. No usa test.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/dat-ret/bin/python}
export PYTHONUNBUFFERED=1
for k in 0 1 2 3 4; do
  o=checkpoints/seg_v2_el_cv${k}_s42
  mkdir -p "$o"
  [ -f "$o/codigo.tgz" ] || tar czf "$o/codigo.tgz" --exclude=__pycache__ src scripts configs tests
  [ -f "$o/final.pt" ] || $PY scripts/train_seg_v2.py --config configs/seg_v2_el.yaml --fold "$k" >> "$o/train.log" 2>&1
  rm -f "$o/last.pt"
  [ -f "$o/val_hist.npz" ] || $PY scripts/ens_seg_v2.py --peso final.pt --csv "configs/splits/cv5/fold${k}_val.csv" \
    --comb "seg_v2_el_cv${k}_s42=seg_v2_el_cv${k}_s42" > "$o/eval.log" 2>&1
  [ -f "$o/val_froc.npz" ] || $PY -c "
import sys; sys.path.insert(0, 'scripts'); from froc_ens_seg_v2 import counts
r = 'seg_v2_el_cv${k}_s42'; counts({r: [r]}, 'configs/splits/cv5/fold${k}_val.csv', 'final.pt')" > "$o/froc.log" 2>&1
  echo "listo: particion $k $(date +%H:%M)"
done
$PY scripts/compare_cv5_variante.py --ref 'seg_v2_e2_cv{}_s42' --var 'seg_v2_el_cv{}_s42' --froc \
  --out docs/registro/cv5_EL_vs_E2.json > checkpoints/seg_v2_el_cv0_s42/compare.log 2>&1
echo "listo: comparacion $(date +%H:%M)"
