#!/usr/bin/env bash
# Entrena y evalua en val una lista de configs, una tras otra. Reanudable:
# repetir el mismo comando saltea lo terminado. No usa test.
# Uso: SEEDS="42" bash scripts/run_seg_v2.sh seg_v2_r1 seg_v2_l1
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/dat-ret/bin/python}
export PYTHONUNBUFFERED=1
for s in ${SEEDS:-42}; do
  for c in "$@"; do
    o=checkpoints/${c}_s$s
    mkdir -p "$o"
    [ -f "$o/eval_val.json" ] && continue
    # copia exacta del codigo usado, por si hay cambios sin commit
    [ -f "$o/codigo.tgz" ] || tar czf "$o/codigo.tgz" --exclude=__pycache__ src scripts configs tests
    $PY scripts/train_seg_v2.py --config "configs/$c.yaml" --seed "$s" >> "$o/train.log" 2>&1
    $PY scripts/eval_seg_v2.py --checkpoint "$o/best.pt" > "$o/eval.log" 2>&1
    echo "listo: $o"
  done
done
