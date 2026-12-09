#!/bin/bash
# Reviewer experiment (2026-12-03): matched END-TO-END reading beside a heavier Toybox scene. Every reader block runs
# the full live loop (on-device OCR on cores 4-5 with 2 threads, OCR cross-check rule) over the SAME 30 clips
# (live_plan_m30.txt: seeded 22 dated + 8 no-date sides), varying only the VLM server:
#   GD/GL = encoder on GPU (tiled kernel), default/low GPU context priority
#   CD/CL = encoder on CPU (--no-mmproj-offload), default/low priority
#   X     = whole VLM on the CPU (-ngl 0 --no-mmproj-offload --no-op-offload)
#   BD/BL = encoder on CPU with prefill in 128-token batches (--no-mmproj-offload -ub 128), default/low priority
#   K     = OCR cross-check, encoder on GPU, default priority (same server as GD)
#   F     = OCR-first: OCR repeat races the cross-check (rule ocrfirst), GD server
#   Y     = delayed VLM fallback: OCR repeat alone for the first OCR_DELAY frames, then the cross-check (rule ocrdelay), GD server
#   A     = app alone for ALONE_S seconds (no server, no OCR)
#   O     = OCR only (no VLM server; OCR-only rules)
# VrApi logged throughout. Toybox must be in front with its toys; the scene is not touched during the session.
#   SERIAL=<headset-ip> setsid nohup ./run_matched_live.sh <session> [ORDER...] > <session>.log 2>&1 &
S=${1:?session}; shift; ORDER=${*:-A GD CD GL CL X X CL GL CD GD A}
SERIAL=${SERIAL:?}; export SERIAL; A="${META_OPT_WORK:-$HOME}/qwen/phone_bench/adbq -s $SERIAL"
APP=${APP:-com.meta.curio.toybox}; export LOOP_PRE="taskset 30" LOOP_THR=2 SKIP_SERVER=1
ALONE_S=${ALONE_S:-300}; GAP_S=${GAP_S:-30}
R=/data/local/tmp/edb/ocr; OUT=$HOME/qwen/phone_bench/dvfs/revision/live2/$S; mkdir -p $OUT
fg() { $A shell "dumpsys activity activities | grep -m1 -E 'topResumedActivity|ResumedActivity:'" 2>/dev/null; }
dev_ms() { for k in 1 2 3 4 5 6 7 8 9 10; do v=$($A shell 'n=$(date +%s%N); echo ${n%??????}' 2>/dev/null | tr -d '\r');
  [[ "$v" =~ ^[0-9]+$ ]] && { echo $v; return; }; sleep 3; done; echo 0; }
fg | grep -q $APP || { echo "ABORT: $APP not in front: $(fg)"; exit 3; }
$A shell "am broadcast -a com.oculus.vrpowermanager.prox_close > /dev/null"
$A shell 'pkill -f "[l]iveloop2"; pkill -f "[l]lama-server-opencl"' > /dev/null 2>&1
$A shell "logcat -c; pkill -f '[l]ogcat -v epoch -s VrApi'; rm -f $R/${S}_vrapi.log"
$A shell "(nohup logcat -v epoch -s VrApi:I -f $R/${S}_vrapi.log > /dev/null 2>&1 &)" < /dev/null
printf "block\tcond\tstart_ms\tend_ms\tvalid\n" > $OUT/blocks.tsv
cp live_plan_m30.txt $OUT/
echo "session $S order: $ORDER"
i=0
for c in $ORDER; do
  i=$((i+1))
  if [ $c = O ]; then              # OCR only: no VLM server, same loop and clips, OCR-only rules (ocr2, conf3_80)
    $A shell 'pkill -f "[l]lama-server-opencl"' > /dev/null 2>&1
    t0=$(dev_ms)
    ./run_live2.sh ${S}_b${i}_$c ocronly opt $APP live_plan_m30.txt || { echo "block $i ($c) failed"; break; }
    t1=$(dev_ms)
    mv $HOME/qwen/phone_bench/dvfs/revision/live2/live2_${S}_b${i}_$c.tsv $OUT/ 2>/dev/null
  elif [ $c = A ]; then
    t0=$(dev_ms); echo "$(date +%T) block $i (A) app alone ${ALONE_S}s"; sleep $ALONE_S; t1=$(dev_ms)
  else
    export LLAMA_SERVER_BIN=llama-server-opencl-prio LLAMA_SERVER_ENV=""
    [ "${c:1:1}" = L ] && LLAMA_SERVER_ENV="GGML_OPENCL_CONTEXT_PRIORITY=low"
    RULE=xcheck; case $c in F) RULE=ocrfirst ;; Y) RULE=ocrdelay ;; esac
    case $c in G?|K|F|Y) EXTRA="" ;; C?) EXTRA="--no-mmproj-offload" ;; B?) EXTRA="--no-mmproj-offload -ub 128" ;; X) EXTRA="-ngl 0 --no-mmproj-offload --no-op-offload" ;; esac
    (cd $HOME/qwen/phone_bench/dvfs && python3 -c "
import e2e_bench as eb
eb.start(eb.sb.TV, eb.BYPASS, '$EXTRA')
eb.read('0003.jpg', False, True)
print('server up: $c [$EXTRA] [$LLAMA_SERVER_ENV]')") || { echo "server start failed for $c"; break; }
    t0=$(dev_ms)
    ./run_live2.sh ${S}_b${i}_$c $RULE opt $APP live_plan_m30.txt || { echo "block $i ($c) failed"; break; }
    t1=$(dev_ms)
    mv $HOME/qwen/phone_bench/dvfs/revision/live2/live2_${S}_b${i}_$c.tsv $OUT/ 2>/dev/null
    $A shell 'pkill -f "[l]lama-server-opencl"' > /dev/null 2>&1
  fi
  v=1; fg | grep -q $APP || { v=0; echo "WARNING: $APP not in front after block $i"; }
  printf "%d\t%s\t%s\t%s\t%s\n" $i $c $t0 $t1 $v >> $OUT/blocks.tsv
  echo "$(date +%T) block $i ($c) done valid=$v"
  [ $v = 0 ] && { echo "WATCHDOG: stopping"; break; }
  sleep $GAP_S
done
$A shell 'pkill -f "[l]iveloop2"; pkill -f "[l]lama-server-opencl"; pkill -f "[l]ogcat -v epoch -s VrApi"' > /dev/null 2>&1
until $A pull $R/${S}_vrapi.log $OUT/vrapi.log > /dev/null 2>&1; do echo "pull failed, retrying"; sleep 30; done
echo "$(date +%T) SESSION_END lines=$(grep -c FPS= $OUT/vrapi.log)"
