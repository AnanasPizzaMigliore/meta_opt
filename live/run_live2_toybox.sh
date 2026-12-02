#!/bin/bash
# Reviewer experiment (2026-11-30 plan): beside Toybox (heavier, 90 Hz), OCR repeat (O, no VLM) vs OCR cross-check
# at default (D) and low (L) GPU context priority, all 148 clips per condition, text finder on 2 of the 4 fast cores
# with 2 threads (the better CPU setting found on 2026-11-30). Counterbalanced: half 1 O D L, half 2 L D O.
# VrApi logged on the headset throughout. Toybox must be in front (it can be started with
#   adbq shell am start -n com.meta.curio.toybox/com.unity3d.player.UnityPlayerActivity ; spawn toys by hand).
#   SERIAL=HEADSET_IP:5555 setsid nohup ./run_live2_toybox.sh <session> > <session>.log 2>&1 &
S=${1:?session}; SERIAL=${SERIAL:?}; export SERIAL; A="${META_OPT_WORK:-$HOME}/qwen/phone_bench/adbq -s $SERIAL"
APP=com.meta.curio.toybox; export LOOP_PRE="taskset 30" LOOP_THR=2
R=/data/local/tmp/edb/ocr; OUT=${META_OPT_WORK:-$HOME}/qwen/phone_bench/dvfs/revision/live2/$S; mkdir -p $OUT
dev_ms() { $A shell 'n=$(date +%s%N); echo ${n%??????}' | tr -d '\r'; }
$A shell "am broadcast -a com.oculus.vrpowermanager.prox_close > /dev/null"
$A shell "logcat -c; pkill -f '[l]ogcat -v epoch -s VrApi'; rm -f $R/${S}_vrapi.log"
$A shell "(nohup logcat -v epoch -s VrApi:I -f $R/${S}_vrapi.log > /dev/null 2>&1 &)" < /dev/null
printf "block\tcond\tstart_ms\tend_ms\tvalid\n" > $OUT/blocks.tsv
i=0
for run in "O h1" "D h1" "L h1" "L h2" "D h2" "O h2"; do
  set -- $run; c=$1; h=$2; i=$((i+1))
  export LLAMA_SERVER_BIN=llama-server-opencl-prio; unset LLAMA_SERVER_ENV
  [ $c = L ] && export LLAMA_SERVER_ENV="GGML_OPENCL_CONTEXT_PRIORITY=low"
  rule=xcheck; [ $c = O ] && rule=ocronly
  $A shell 'pkill -f "[l]iveloop2"; pkill -f "[l]lama-server-opencl"' > /dev/null 2>&1
  t0=$(dev_ms)
  ./run_live2.sh ${S}_b${i}_$c $rule opt $APP live_plan_$h.txt || { echo "run $i failed"; break; }
  t1=$(dev_ms); printf "%d\t%s\t%s\t%s\t1\n" $i $c $t0 $t1 >> $OUT/blocks.tsv
  mv ${META_OPT_WORK:-$HOME}/qwen/phone_bench/dvfs/revision/live2/live2_${S}_b${i}_$c.tsv $OUT/ 2>/dev/null
  echo "$(date +%T) block $i ($c $h) done"
done
$A shell 'pkill -f "[l]iveloop2"; pkill -f "[l]lama-server-opencl"; pkill -f "[l]ogcat -v epoch -s VrApi"' > /dev/null 2>&1
$A pull $R/${S}_vrapi.log $OUT/vrapi.log > /dev/null 2>&1
echo "$(date +%T) SESSION_END lines=$(grep -c FPS= $OUT/vrapi.log)"
