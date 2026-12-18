#!/usr/bin/env bash
# ENS: combinaciones de R1 y E2 ya entrenados, en val (ver BITACORA_SEG_V2.md, Enmienda 3).
set -euo pipefail
cd "$(dirname "$0")/.."
${PY:-$HOME/miniconda3/envs/dat-ret/bin/python} scripts/ens_seg_v2.py --comb \
  seg_v2_ens_control=seg_v2_r1_s42 \
  seg_v2_ens_r1x3=seg_v2_r1_s42+seg_v2_r1_s43+seg_v2_r1_s44 seg_v2_ens_e2x3=seg_v2_e2_s42+seg_v2_e2_s43+seg_v2_e2_s44 \
  seg_v2_ens_r1x3e2x3=seg_v2_r1_s42+seg_v2_r1_s43+seg_v2_r1_s44+seg_v2_e2_s42+seg_v2_e2_s43+seg_v2_e2_s44 \
  seg_v2_ens_r1r1_a=seg_v2_r1_s42+seg_v2_r1_s43 seg_v2_ens_r1r1_b=seg_v2_r1_s43+seg_v2_r1_s44 seg_v2_ens_r1r1_c=seg_v2_r1_s42+seg_v2_r1_s44 \
  seg_v2_ens_r1e2_a=seg_v2_r1_s42+seg_v2_e2_s42 seg_v2_ens_r1e2_b=seg_v2_r1_s43+seg_v2_e2_s43 seg_v2_ens_r1e2_c=seg_v2_r1_s44+seg_v2_e2_s44
