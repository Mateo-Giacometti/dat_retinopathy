#!/bin/bash
# Runner nocturno optimizaciones O1,O2,O3,O5 (secuencial, 1 GPU).
# Por run: entrena -> eval test fijo -> eval val externa.
# Uso: setsid nohup ./scripts/run_opt.sh < /dev/null > /tmp/opt.log 2>&1 &
set -u
cd /home/mateo/Desktop/dat_retinopathy
PY="/home/mateo/miniconda3/envs/dat-ret/bin/python"
EXT="maples,diaretdb1,tjdr,tjdr_uwf"

for R in O1 O2 O3 O5; do
  echo "===== [$R] $(date) inicio train ====="
  $PY scripts/train_segmenter.py --config configs/segmenter_abl_${R}.yaml
  echo "===== [$R] $(date) fin train, inicio eval test fijo ====="
  $PY scripts/eval_segmenter.py --checkpoint checkpoints/seg_abl_${R}/best.pt \
      --split test --out checkpoints/seg_abl_${R}/eval_test.json
  echo "===== [$R] $(date) eval externa ====="
  $PY scripts/eval_segmenter.py --checkpoint checkpoints/seg_abl_${R}/best.pt \
      --split test --datasets "$EXT" --out checkpoints/seg_abl_${R}/eval_external.json
  echo "===== [$R] $(date) DONE ====="
done
echo "===== OPT COMPLETA $(date) ====="
