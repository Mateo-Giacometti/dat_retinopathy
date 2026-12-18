#!/usr/bin/env bash
# Evaluacion UNICA de segmentacion v2 en test (DDR 225 + IDRiD 27). Ver BITACORA_SEG_V2.md,
# "Sistema final de segmentacion v2". Umbrales fijados en val; nada se ajusta con test.
# Solo con autorizacion explicita del usuario:  AUTORIZACION_TEST=si bash scripts/run_test_seg_v2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/dat-ret/bin/python}
S=checkpoints/seg_v2_sistema_r1e2
[ "${AUTORIZACION_TEST:-}" = si ] || { echo "falta AUTORIZACION_TEST=si (el test se usa una sola vez)"; exit 1; }
[ ! -f "$S/eval_test.json" ] || { echo "el test ya se evaluo: $S/eval_test.json"; exit 1; }
[ -f "$S/eval_val.json" ] || { echo "faltan los umbrales de val del sistema"; exit 1; }
date > "$S/test_inicio.txt"
[ -f configs/splits/seg_v2_test.csv ] || $PY scripts/prepare_seg_v2.py --test
for r in seg_v2_e2_s42 seg_v2_r1_s42; do
  $PY scripts/eval_seg_v2.py --split test --checkpoint checkpoints/$r/best.pt \
    --thresholds checkpoints/$r/eval_val.json > checkpoints/$r/eval_test.log 2>&1
done
# El sistema va al final: su eval_test.json marca que la evaluacion termino.
$PY scripts/eval_seg_v2.py --split test --checkpoint checkpoints/seg_v2_r1_s42/best.pt \
  checkpoints/seg_v2_e2_s42/best.pt --thresholds "$S/eval_val.json" --out-dir "$S" > "$S/eval_test.log" 2>&1
# Sin --compare: su Dice ajusta umbrales sobre los datos que compara, y eso en test no va.
echo "listo $(date +%H:%M)"
