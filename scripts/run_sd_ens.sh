#!/usr/bin/env bash
# Secundario de SD: ensamble R1 + E2 + SD en la CV de 5 (epoca fija 10), contra R1 + E2.
# Reanudable. No usa test.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/dat-ret/bin/python}
export PYTHONUNBUFFERED=1
for k in 0 1 2 3 4; do
  [ -f "checkpoints/seg_v2_mix3_cv${k}/val_hist.npz" ] || $PY scripts/ens_seg_v2.py --peso final.pt \
    --csv "configs/splits/cv5/fold${k}_val.csv" --comb \
    "seg_v2_mix3_cv${k}=seg_v2_r1_cv${k}_s42+seg_v2_e2_cv${k}_s42+seg_v2_sd_cv${k}_s42" \
    > "checkpoints/seg_v2_sd_cv${k}_s42/eval_mix3.log" 2>&1
  echo "listo: particion $k $(date +%H:%M)"
done
$PY scripts/compare_cv5_variante.py --ref 'seg_v2_mix_cv{}' --var 'seg_v2_mix3_cv{}' \
  --out docs/registro/cv5_mix3_vs_mix.json > checkpoints/seg_v2_mix3_cv0/compare.log 2>&1
echo "listo: comparacion $(date +%H:%M)"
