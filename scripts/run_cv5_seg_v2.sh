#!/usr/bin/env bash
# CV: R1 y E2 en 5 particiones, epoca fija 10, y prediccion de la particion no vista.
# Reanudable: repetir el comando saltea lo terminado. No usa test.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/dat-ret/bin/python}
export PYTHONUNBUFFERED=1
for k in 0 1 2 3 4; do
  for c in seg_v2_r1 seg_v2_e2; do
    o=checkpoints/${c}_cv${k}_s42
    mkdir -p "$o"
    [ -f "$o/codigo.tgz" ] || tar czf "$o/codigo.tgz" --exclude=__pycache__ src scripts configs tests
    [ -f "$o/final.pt" ] || $PY scripts/train_seg_v2.py --config "configs/$c.yaml" --fold "$k" >> "$o/train.log" 2>&1
    rm -f "$o/last.pt"  # solo servia para reanudar
  done
  [ -f "checkpoints/seg_v2_mix_cv${k}/val_hist.npz" ] || $PY scripts/ens_seg_v2.py --peso final.pt \
    --csv "configs/splits/cv5/fold${k}_val.csv" --comb \
    "seg_v2_r1_cv${k}_s42=seg_v2_r1_cv${k}_s42" "seg_v2_e2_cv${k}_s42=seg_v2_e2_cv${k}_s42" \
    "seg_v2_mix_cv${k}=seg_v2_r1_cv${k}_s42+seg_v2_e2_cv${k}_s42" > "checkpoints/seg_v2_r1_cv${k}_s42/eval.log" 2>&1
  echo "listo: particion $k $(date +%H:%M)"
done
