#!/usr/bin/env bash
# FROC del promedio R1 + E2: fotos no vistas de la CV y, despues, val. Reanudable. No usa test.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/dat-ret/bin/python}
export PYTHONUNBUFFERED=1
for x in "cv froc_cv5" "val froc_ENS"; do
  set -- $x
  [ -f "docs/registro/$2.json" ] || $PY scripts/froc_ens_seg_v2.py --modo $1 --out "docs/registro/$2.json" > "checkpoints/$2.log" 2>&1
  echo "listo: $2 $(date +%H:%M)"
done
