#!/bin/bash
# Per-kernel GPU durations of one VLM read (profiling build of llama-mtmd-cli, OpenCL event timestamps), headset idle.
#   E = vision encoder on the GPU (language model on the CPU, no op offload): encoder kernels only
#   L = encoder on the CPU, language model on the GPU (prefill + decode); optional UB = ubatch size
# Output: <out>/<crop>_<mode>[_ub<N>].csv (op, kernel, duration ms, sizes) + .trace.json
SERIAL=${SERIAL:?}; A="$HOME/qwen/phone_bench/adbq -s $SERIAL"; R=/data/local/tmp/edb; K=$R/kprof
OUT=$HOME/qwen/phone_bench/dvfs/revision/kprof/out; mkdir -p $OUT
LOC=$HOME/<clips>/loc
$A shell "mkdir -p $K"
$A push $HOME/llama.cpp/build-android-opencl-prof/bin/llama-mtmd-cli $K/ > /dev/null
$A push $HOME/meta_opt/bench/prompt.txt $K/prompt.txt > /dev/null
for c in p014_a_rot0/x2/f024.jpg p034_b_rot0/x2/f012.jpg; do
  n=$(echo $c | tr '/' '_' | sed 's/.jpg//'); $A push $LOC/$c $K/$n.jpg > /dev/null
  for m in ${MODES:-E L}; do
    case $m in E) ex="-ngl 0 --no-op-offload" ;; L) ex="-ngl 99 --no-mmproj-offload ${UB:+-ub $UB}" ;; esac
    tag=${n}_${m}${UB:+_ub$UB}
    $A shell "cd $K && rm -f cl_profiling.csv cl_trace.json && GGML_OPENCL_A7X_F32_LM_BYPASS=0 LD_LIBRARY_PATH=$R taskset 3c ./llama-mtmd-cli \
      -m $R/qwen35_groupA_a3_Q4_0_tv.gguf --mmproj $R/qwen35_groupA_a3_mmproj_Q8_0.gguf -t 4 -c 4096 --image-max-tokens 1024 \
      --image-min-tokens 64 --image $n.jpg -p \"\$(cat prompt.txt)\" -n 24 --temp 0 $ex > $tag.log 2>&1; tail -c 300 $tag.log; ls -la cl_profiling.csv"
    $A pull $K/cl_profiling.csv $OUT/$tag.csv > /dev/null; $A pull $K/cl_trace.json $OUT/$tag.trace.json > /dev/null; $A pull $K/$tag.log $OUT/ > /dev/null
    echo "== $tag: $(wc -l < $OUT/$tag.csv) kernels"
  done
done
