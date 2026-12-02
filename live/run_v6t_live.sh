#!/bin/bash
# Live replay with PP-OCRv6 tiny (on-device port, v6 tiny dictionary): OCR-only rules, then the cross-check
# (optimised reader, default priority); no foreground app, as the PP-OCRv5 runs of Table 4.
cd "$(dirname "$0")"
export SERIAL=HEADSET_SERIAL DET=PP-OCRv6_tiny_det.onnx REC=PP-OCRv6_tiny_rec.onnx DICT=v6tiny_dict.txt
$HOME/qwen/phone_bench/adbq -s $SERIAL shell "pkill -f '[l]lama-server-opencl'"
./run_live2.sh v6t_ocronly ocronly opt none && sleep 30 && ./run_live2.sh v6t_xcheck xcheck opt none
echo "V6T_ALL_DONE $?"
