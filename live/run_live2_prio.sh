#!/bin/bash
# 148 clips with Discover in front, cross-check, optimised runtime, default (D) vs low (L) GPU context priority,
# counterbalanced: half 1 D then L, half 2 L then D. VrApi logged on the headset for the whole session.
#   SERIAL=HEADSET_IP:5555 ./run_live2_prio.sh <session>
S=${1:?session}; SERIAL=${SERIAL:?}; export SERIAL; A="${META_OPT_WORK:-$HOME}/qwen/phone_bench/adbq -s $SERIAL"
R=/data/local/tmp/edb/ocr; OUT=${META_OPT_WORK:-$HOME}/qwen/phone_bench/dvfs/revision/live2/$S; mkdir -p $OUT
dev_ms() { $A shell 'n=$(date +%s%N); echo ${n%??????}' | tr -d '\r'; }
$A shell "logcat -c; pkill -f '[l]ogcat -v epoch -s VrApi'; rm -f $R/${S}_vrapi.log"
$A shell "(nohup logcat -v epoch -s VrApi:I -f $R/${S}_vrapi.log > /dev/null 2>&1 &)" < /dev/null
printf "block\tcond\tstart_ms\tend_ms\tvalid\n" > $OUT/blocks.tsv
i=0
for run in "D h1" "L h1" "L h2" "D h2"; do
  set -- $run; c=$1; h=$2; i=$((i+1))
  export LLAMA_SERVER_BIN=llama-server-opencl-prio
  if [ $c = L ]; then export LLAMA_SERVER_ENV="GGML_OPENCL_CONTEXT_PRIORITY=low"; else unset LLAMA_SERVER_ENV; fi
  $A shell 'pkill -f "[l]iveloop2"; pkill -f "[l]lama-server-opencl"' > /dev/null 2>&1
  t0=$(dev_ms)
  ./run_live2.sh ${S}_b${i}_$c xcheck opt com.meta.samples.discover live_plan_$h.txt || { echo "run $i failed"; break; }
  t1=$(dev_ms); printf "%d\t%s\t%s\t%s\t1\n" $i $c $t0 $t1 >> $OUT/blocks.tsv
  mv ${META_OPT_WORK:-$HOME}/qwen/phone_bench/dvfs/revision/live2/live2_${S}_b${i}_$c.tsv $OUT/ 2>/dev/null
  echo "$(date +%T) block $i ($c $h) done"
done
$A shell 'pkill -f "[l]iveloop2"; pkill -f "[l]lama-server-opencl"; pkill -f "[l]ogcat -v epoch -s VrApi"' > /dev/null 2>&1
$A pull $R/${S}_vrapi.log $OUT/vrapi.log > /dev/null 2>&1
echo "$(date +%T) SESSION_END lines=$(grep -c FPS= $OUT/vrapi.log)"
