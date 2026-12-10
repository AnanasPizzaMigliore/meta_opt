#!/bin/bash
# 2026-12-10: split-dispatch GPU encoder (H2) and bounded prefill (H1) beside Quill Player, fixed crops.
#   SERIAL=<ip>:5555 setsid nohup live/run_split_session.sh [verify|main|h1|all] > split_session.log 2>&1 &
# verify : push the split build; test-backend-ops MUL_MAT with the split forced on every eligible op vs off;
#          per-kernel GPU durations of one small and one large crop with and without the split, beside Quill.
# main   : bench/matched_gpu.py beside Quill, order A GD SD SD GD GD SD A (G = original GPU encoder,
#          S = same binary with GGML_OPENCL_SPLIT_MS=2.5), 24 crops per block, same arrival times.
# h1     : same, order A CD MD KD KD MD CD A (CPU encoder; LM prefill unbatched / -ub 128 / -ub 32).
# Every reader condition uses the same server binary (llama-server-opencl-split): the split is off unless the env
# var is set, and the build differs from llama-server-opencl-prio only by the split code.
set -u
MODE=${1:-all}; SERIAL=${SERIAL:?}; export SERIAL
A="$HOME/qwen/phone_bench/adbq -s $SERIAL"
R=/data/local/tmp/edb; K=$R/kprof; LOC=$HOME/qwen/phone_bench/questcap_captures/pilot2/loc
LL=$HOME/llama.cpp
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUTM=$HOME/qwen/phone_bench/dvfs/revision/matched
QACT=com.facebook.arvr.quillplayer/com.facebook.arvr.demoquillplayer.QuillPlayerVrActivity
QAPP=${QACT%%/*}
export E2E_ADB=$HOME/qwen/phone_bench/adbq APP=$QAPP MATCHED_BIN=llama-server-opencl-split SPLIT_MS=${SPLIT_MS:-2.5}
ts() { date +%T; }

$A get-state > /dev/null 2>&1 || { echo "$(ts) ABORT: headset not reachable"; exit 2; }
$A shell "am broadcast -a com.oculus.vrpowermanager.prox_close > /dev/null"

quill_front() {
  if ! $A shell "dumpsys activity activities | grep -m1 topResumedActivity" | grep -q $QAPP; then
    echo "$(ts) starting Quill"; $A shell "am start -n $QACT" > /dev/null; sleep 60
  fi
  $A shell "dumpsys activity activities | grep -m1 topResumedActivity" | grep -q $QAPP || { echo "$(ts) ABORT: Quill not in front"; exit 3; }
}

push() {
  echo "$(ts) pushing split build"
  $A push $LL/build-android-opencl/bin/llama-server $R/llama-server-opencl-split > /dev/null
  $A push $LL/build-android-opencl/bin/test-backend-ops $R/test-backend-ops-split > /dev/null
  $A shell "mkdir -p $K"
  $A push $LL/build-android-opencl-prof/bin/llama-mtmd-cli $K/llama-mtmd-cli-split > /dev/null
  $A shell "chmod 755 $R/llama-server-opencl-split $R/test-backend-ops-split $K/llama-mtmd-cli-split"
}

verify() {
  V=$HERE/data/compositor/split_verify; mkdir -p $V
  echo "$(ts) test-backend-ops MUL_MAT, split off / forced on (GGML_OPENCL_SPLIT_MS=0.0001), tiled F32 on"
  for sm in "" 0.0001; do
    [ -s $V/tbo_MUL_MAT_split${sm:-off}.log ] && grep -q "tests passed" $V/tbo_MUL_MAT_split${sm:-off}.log && { echo "  split=${sm:-off}: already run"; continue; }
    $A shell "cd $R && GGML_OPENCL_A7X_F32_LM_BYPASS=0 ${sm:+GGML_OPENCL_SPLIT_MS=$sm GGML_OPENCL_SPLIT_LOG=1} LD_LIBRARY_PATH=$R ./test-backend-ops-split -o MUL_MAT -b GPUOpenCL 2>&1" \
      > $V/tbo_MUL_MAT_split${sm:-off}.log
    echo "  split=${sm:-off}: $(grep -c 'OK' $V/tbo_MUL_MAT_split${sm:-off}.log) OK, $(grep -c 'FAIL' $V/tbo_MUL_MAT_split${sm:-off}.log) FAIL, $(grep -c 'ggml_opencl: split' $V/tbo_MUL_MAT_split${sm:-off}.log) split ops; $(grep -m1 'tests passed' $V/tbo_MUL_MAT_split${sm:-off}.log)"
  done
  quill_front
  echo "$(ts) kernel profile beside Quill, small + large crop, split off / ${SPLIT_MS} ms"
  $A push $HERE/bench/prompt.txt $K/prompt.txt > /dev/null
  for c in p014_a_rot0/x2/f024.jpg p034_b_rot0/x2/f012.jpg; do $A push $LOC/$c $K/$(echo $c | tr '/' '_') > /dev/null; done
  for n in p014_a_rot0_x2_f024 p034_b_rot0_x2_f012; do
    for sm in "" $SPLIT_MS; do
      tag=${n}_E_split${sm:-off}_quill
      $A shell "cd $K && rm -f cl_profiling.csv cl_trace.json && GGML_OPENCL_A7X_F32_LM_BYPASS=0 ${sm:+GGML_OPENCL_SPLIT_MS=$sm GGML_OPENCL_SPLIT_LOG=1} LD_LIBRARY_PATH=$R taskset 3c ./llama-mtmd-cli-split \
        -m $R/qwen35_groupA_a3_Q4_0_tv.gguf --mmproj $R/qwen35_groupA_a3_mmproj_Q8_0.gguf -t 4 -c 4096 --image-max-tokens 1024 \
        --image-min-tokens 64 --image $n.jpg -p \"\$(cat prompt.txt)\" -n 24 --temp 0 -ngl 0 --no-op-offload > $tag.log 2>&1"
      $A pull $K/cl_profiling.csv $V/$tag.csv > /dev/null; $A pull $K/$tag.log $V/$tag.log > /dev/null
      gzip -f $V/$tag.csv
      echo "  $tag: answer: $(grep -m1 -o 'The expiration date[^.]*' $V/$tag.log)"
      zcat $V/$tag.csv.gz | python3 -c "
import sys,csv
d=[float(r[2]) for r in csv.reader(sys.stdin) if r and r[0]!='op name']
d.sort(); print(f'    {len(d)} dispatches, total {sum(d):.0f} ms, max {d[-1]:.1f} ms, p99 {d[int(.99*(len(d)-1))]:.1f} ms, >3.5 ms: {sum(1 for x in d if x>3.5)} ({sum(x for x in d if x>3.5):.0f} ms)')"
    done
  done
}

session() {  # $1 name, $2.. order
  name=$1; shift
  quill_front
  ACT=$QACT setsid nohup $HERE/live/keep_front.sh $OUTM/$name.log > $OUTM/${name}_keep_front.log 2>&1 &
  (cd $HERE/bench && python3 matched_gpu.py $name "$@") 2>&1 | tee $OUTM/$name.log
  echo "SESSION_END" >> $OUTM/$name.log
  mkdir -p $HERE/data/compositor/$name
  cp $OUTM/$name/* $OUTM/$name.log $OUTM/${name}_keep_front.log $HERE/data/compositor/$name/ 2>/dev/null
  gzip -f $HERE/data/compositor/$name/vrapi.log 2>/dev/null
}

mkdir -p $OUTM
case $MODE in
  verify) push; verify ;;
  main)   session matched_split_quill A GD SD SD GD GD SD A ;;
  h1)     session matched_ub_quill A CD MD KD KD MD CD A ;;
  # 2026-12-10 (after R32/R33): per-frame compositor trace beside Quill (12 crops, traced blocks), then an independent
  # repeat of the split session in counterbalanced order
  trace)  TRACE_CFG=$HERE/live/trace_compositor.cfg N_READS=12 ALONE_S=120 session matched_trace_quill A GD SD SD GD A ;;
  repeat) session matched_split_quill2 A SD GD GD SD SD GD A ;;
  tr)     TRACE_CFG=$HERE/live/trace_compositor.cfg N_READS=12 ALONE_S=120 session matched_trace_quill A GD SD SD GD A
          session matched_split_quill2 A SD GD GD SD SD GD A ;;
  all)    push; verify
          V=$HERE/data/compositor/split_verify
          # pass = the forced-split run fails exactly the tests the unsplit run fails (pre-existing f16 x f32 failures)
          fails() { sed 's/\x1b\[[0-9;]*m//g' $1 | grep 'FAIL$' | grep -o 'MUL_MAT(.*)' | sort; }
          if grep -q "tests passed" $V/tbo_MUL_MAT_split0.0001.log 2>/dev/null && [ "$(fails $V/tbo_MUL_MAT_split0.0001.log)" = "$(fails $V/tbo_MUL_MAT_splitoff.log)" ]; then
            session matched_split_quill A GD SD SD GD GD SD A
          else
            echo "$(ts) GATE: forced-split MUL_MAT tests did not all pass; skipping the split session"
          fi
          session matched_ub_quill A CD MD KD KD MD CD A ;;
esac
echo "$(ts) ALL_DONE"
