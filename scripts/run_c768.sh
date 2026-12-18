#!/usr/bin/env bash
# C768: control a 512 px y corrida a 768 px desde best.pt; despues, logits de EyePACS val.
# Reanudable. Ver docs/BITACORA_CLASIFICACION.md, seccion 4.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/dat-ret/bin/python}
export PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
# Antes va el FROC de segmentacion; si falla, C768 sigue igual.
bash scripts/run_froc_ens.sh || echo "FALLO: FROC, ver checkpoints/froc_*.log"
for x in "512 4" "768 2"; do
  set -- $x
  o=checkpoints/cls_c$1_s42
  mkdir -p "$o"
  [ -f "$o/codigo.tgz" ] || tar czf "$o/codigo.tgz" --exclude=__pycache__ src scripts configs tests
  [ -f "$o/final.pt" ] || $PY scripts/finetune_res.py --size $1 --micro $2 --img-dir data/processed/eyepacs_$1 --name cls_c$1_s42 >> "$o/train.log" 2>&1
  [ -f "$o/logits_val.npz" ] || $PY scripts/cls_logits_tta.py --checkpoint "$o/final.pt" --lista data/splits/eyepacs_val.csv --img-dir data/processed/eyepacs_$1 --bs 4 --out "$o/logits_val.npz" > "$o/logits.log" 2>&1
  echo "listo: $o $(date +%H:%M)"
done
