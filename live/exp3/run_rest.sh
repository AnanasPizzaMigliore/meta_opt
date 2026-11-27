#!/bin/bash
cd "$(dirname "$0")/.."
run() { local name=$1; shift; mkdir -p exp3/$name
  for p in onloc_test/part_*; do env "$@" ./onloc_dump_x86 PP-OCRv5_mobile_det.onnx latin_PP-OCRv5_mobile_rec.onnx latin_dict.txt $p exp3/$name/$(basename $p).tsv "" 1 & done
  wait; cat exp3/$name/part_*.tsv > exp3/$name.tsv; echo "$(date +%T) $name done $(wc -l < exp3/$name.tsv)"; }
top() { local name=$1; shift; env "$@" ./onloc_dump_x86 PP-OCRv5_mobile_det.onnx latin_PP-OCRv5_mobile_rec.onnx latin_dict.txt onloc_test/part_16 exp3/$name/part_16.tsv "" 1
  cat exp3/$name/part_*.tsv > exp3/$name.tsv; echo "$(date +%T) $name topped up $(wc -l < exp3/$name.tsv)"; }
top v0_base X=1 & top v1_det960 ONLOC_DET_SIDE=960 & wait
run v3_det960_ratio12 ONLOC_DET_SIDE=960 ONLOC_MAX_RATIO=12
run v4_det1280_ratio12 ONLOC_DET_SIDE=1280 ONLOC_MAX_RATIO=12
echo EXP3_DONE
