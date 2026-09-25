#!/bin/bash
# Resume post-reboot: A3 ya entrenado (falta su eval), luego A4/A5/A6.
# Uso: setsid nohup ./scripts/run_ablation_resume.sh < /dev/null > /tmp/ablation2.log 2>&1 &
set -u
cd /home/mateo/Desktop/dat_retinopathy
PY="/home/mateo/miniconda3/envs/dat-ret/bin/python"
EXT="maples,diaretdb1,tjdr,tjdr_uwf"

echo "===== [A3] $(date) eval test fijo (train ya hecho) ====="
$PY scripts/eval_segmenter.py --checkpoint checkpoints/seg_abl_A3/best.pt \
    --split test --out checkpoints/seg_abl_A3/eval_test.json
echo "===== [A3] $(date) eval externa ====="
$PY scripts/eval_segmenter.py --checkpoint checkpoints/seg_abl_A3/best.pt \
    --split test --datasets "$EXT" --out checkpoints/seg_abl_A3/eval_external.json
echo "===== [A3] $(date) DONE ====="

for R in A4 A5 A6; do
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
echo "===== ABLACION COMPLETA $(date) ====="
