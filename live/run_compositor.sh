#!/bin/bash
# Experiment 1: does the reading loop make the foreground XR app miss frames?
# Blocks of BLOCK_S seconds in counterbalanced order (default A B C C B A):
#   A  foreground app alone (reader server stopped)
#   B  app + live loop, optimised runtime (cross-check rule)
#   C  app + live loop, stock runtime
# The headset's per-second compositor line (VrApi: FPS, stale frames, app GPU time, clocks, temperature) is
# streamed to the host for the whole session; block boundaries use the headset's clock. A watchdog checks every
# 30 s that the app is still in front and stops the session if it is not, twice in a row.
#   SERIAL=HEADSET_IP:5555 ./run_compositor.sh [OUT_NAME]
set -u
NAME=${1:-comp_$(date +%m%d_%H%M)}
SERIAL=${SERIAL:?set SERIAL to the headset serial}; export ANDROID_SERIAL=$SERIAL
APP=${APP:-com.meta.samples.discover}; ORDER=${ORDER:-A B C C B A}; BLOCK_S=${BLOCK_S:-600}; GAP_S=${GAP_S:-60}
A="${META_OPT_WORK:-$HOME}/qwen/phone_bench/adbq -s $SERIAL"; export E2E_ADB=${META_OPT_WORK:-$HOME}/qwen/phone_bench/adbq
H=$(dirname "$(readlink -f "$0")"); R=/data/local/tmp/edb/ocr
OUT=${META_OPT_WORK:-$HOME}/qwen/phone_bench/dvfs/revision/compositor/$NAME; mkdir -p "$OUT"
fg_ok() { $A shell "dumpsys activity activities | grep -m1 topResumedActivity" 2>/dev/null | grep -q "$APP"; }
dev_ms() { $A shell 'n=$(date +%s%N); echo ${n%??????}' | tr -d '\r'; }   # mksh arithmetic is 32-bit: trim digits
stop_loop() { $A shell 'pkill -f "[l]iveloop2" ; pkill -f "[l]lama-server-opencl"' > /dev/null 2>&1; }

fg_ok || { echo "ABORT: $APP is not in front"; exit 3; }
$A push $H/liveloop2 $H/latin_dict.txt $R/ > /dev/null && $A push $H/live_plan.txt $R/live_plan_run.txt > /dev/null
stop_loop
$A shell "logcat -c; pkill -f '[l]ogcat -v epoch -s VrApi'; rm -f $R/${NAME}_vrapi.log"
$A shell "(nohup logcat -v epoch -s VrApi:I -f $R/${NAME}_vrapi.log > /dev/null 2>&1 &)" < /dev/null   # logged on the headset
printf "block\tcond\tstart_ms\tend_ms\tvalid\n" > "$OUT/blocks.tsv"
echo "session $NAME: order $ORDER, ${BLOCK_S}s blocks, ${GAP_S}s gaps -> $OUT"
i=0; status=0
for cond in $ORDER; do
  i=$((i+1))
  if [ "$cond" != A ]; then
    # B optimised, C stock; D optimised on the priority-capable server at default priority, L the same at low
    # context priority (Qualcomm cl_qcom_priority_hint)
    unset LLAMA_SERVER_BIN LLAMA_SERVER_ENV
    case $cond in
      B) CONF="+stop_if"; CFG=opt ;;
      C) CONF="orig"; CFG=stock ;;
      D) CONF="+stop_if"; CFG=opt; export LLAMA_SERVER_BIN=llama-server-opencl-prio ;;
      L) CONF="+stop_if"; CFG=opt; export LLAMA_SERVER_BIN=llama-server-opencl-prio LLAMA_SERVER_ENV="GGML_OPENCL_CONTEXT_PRIORITY=low" ;;
      # N, T: as L, with the CPU text finder at nice 19 (N) or on 2 of the 4 fast cores with 2 threads (T)
      N|T) CONF="+stop_if"; CFG=opt; export LLAMA_SERVER_BIN=llama-server-opencl-prio LLAMA_SERVER_ENV="GGML_OPENCL_CONTEXT_PRIORITY=low" ;;
    esac
    case $cond in N) PRE="nice -n 19 taskset 3c"; THR=4 ;; T) PRE="taskset 30"; THR=2 ;; *) PRE="taskset 3c"; THR=4 ;; esac
    (cd "$(dirname "$(readlink -f "$0")")/../bench" && python3 -c "
import e2e_bench as eb
m, env, extra, tf, stop, lv = eb.CONFIGS['$CONF']
eb.start(m, env, extra); eb.read('0003.jpg', tf, stop)") > /dev/null 2>&1 || { echo "server start failed"; status=4; break; }
  fi
  t0=$(dev_ms)
  if [ "$cond" != A ]; then
    $A shell "cd $R && (LD_LIBRARY_PATH=$R nohup timeout $BLOCK_S $PRE ./liveloop2 PP-OCRv5_mobile_det.onnx latin_PP-OCRv5_mobile_rec.onnx latin_dict.txt live_plan_run.txt frames xcheck live_prefix_$CFG.json live_suffix_$CFG.json 8898 $THR > ${NAME}_b${i}_$cond.tsv 2> ${NAME}_b${i}_$cond.err &)"
  fi
  echo "$(date +%T) block $i ($cond) started"
  miss=0; valid=1; el=0
  while [ $el -lt $BLOCK_S ]; do
    sleep 30; el=$((el+30))
    if fg_ok; then miss=0; else miss=$((miss+1)); echo "$(date +%T)   $APP not in front ($miss)"; fi
    [ $miss -ge 2 ] && { valid=0; break; }
  done
  t1=$(dev_ms); stop_loop
  printf "%d\t%s\t%s\t%s\t%d\n" $i $cond $t0 $t1 $valid >> "$OUT/blocks.tsv"
  [ "$cond" != A ] && $A pull $R/${NAME}_b${i}_$cond.tsv "$OUT/" > /dev/null 2>&1
  echo "$(date +%T) block $i ($cond) done, valid=$valid"
  [ $valid = 0 ] && { echo "WATCHDOG: session stopped"; status=5; break; }
  [ $i -lt $(echo $ORDER | wc -w) ] && sleep $GAP_S
done
$A shell "pkill -f '[l]ogcat -v epoch -s VrApi'"; $A pull $R/${NAME}_vrapi.log "$OUT/vrapi.log" > /dev/null 2>&1
echo "$(date +%T) SESSION_END status=$status lines=$(grep -c FPS= "$OUT/vrapi.log")"
exit $status
