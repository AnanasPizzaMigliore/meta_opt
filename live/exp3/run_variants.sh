#!/bin/bash
# Experiment 3: localisation speed variants of the OCR port on all 2,292 recorded frames (x86, 16 parallel
# single-thread processes per variant; timings are relative, the chosen variant is timed again on the headset).
cd "$(dirname "$0")/.."
run() {  # name, env...
  local name=$1; shift
  mkdir -p exp3/$name
  for p in onloc_test/part_*; do
    env "$@" ./onloc_dump_x86 PP-OCRv5_mobile_det.onnx latin_PP-OCRv5_mobile_rec.onnx latin_dict.txt $p exp3/$name/$(basename $p).tsv "" 1 &
  done
  wait; cat exp3/$name/part_*.tsv > exp3/$name.tsv; echo "$(date +%T) $name done $(wc -l < exp3/$name.tsv)"
}
ls PP-OCRv5_mobile_det.onnx latin_PP-OCRv5_mobile_rec.onnx > /dev/null || exit 1
run v0_base X=1
run v1_det960 ONLOC_DET_SIDE=960
run v2_ratio12 ONLOC_MAX_RATIO=12
run v3_det960_ratio12 ONLOC_DET_SIDE=960 ONLOC_MAX_RATIO=12
run v4_det1280_ratio12 ONLOC_DET_SIDE=1280 ONLOC_MAX_RATIO=12
echo EXP3_DONE
