#!/usr/bin/env bash
# E1: grid de inferencia en val (nunca test). Uso:
#   bash scripts/run_e1_grid.sh [checkpoint] [out_dir]
set -euo pipefail
CKPT=${1:-checkpoints/seg_abl_A2_val/best.pt}
OUT=${2:-checkpoints/seg_abl_A2_val}
mkdir -p "$OUT"
for P in 256 384; do
  for S in 128 64; do
    echo "== val patch=$P stride=$S"
    python scripts/eval_segmenter.py --checkpoint "$CKPT" --split val \
      --datasets ddr,idrid,tjdr_uwf --patch-size "$P" --stride "$S" \
      --out "$OUT/eval_val_p${P}_s${S}.json"
  done
done
