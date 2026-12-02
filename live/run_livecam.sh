#!/bin/bash
# Experiment 2: live camera trials. The capture app (questcap_live.apk, open in front) records each trial from the
# passthrough camera; liveloop2 in live mode reads its newest frames on the headset and writes the answer back.
#   SERIAL=HEADSET_IP:5555 ./run_livecam.sh TRIALS.txt [SESSION_NAME]
# TRIALS.txt: one trial per line "SEQ PRODUCT CLIP" (e.g. "1 207 b"); make_trials.py writes a randomised list.
# Env: SECONDS_REC (20), DELAY_S (8: time to pick up the package after the first beep), RULE (xcheck), CFG (opt),
#      START_AT (first SEQ to run, to resume after an interruption).
set -u
TRIALS=${1:?trial list}; NAME=${2:-livecam_$(date +%m%d_%H%M)}
SERIAL=${SERIAL:?set SERIAL}; export ANDROID_SERIAL=$SERIAL E2E_ADB=${META_OPT_WORK:-$HOME}/qwen/phone_bench/adbq
SECONDS_REC=${SECONDS_REC:-20}; DELAY_S=${DELAY_S:-8}; RULE=${RULE:-xcheck}; CFG=${CFG:-opt}; START_AT=${START_AT:-1}
PKG=org.example.questcap; APPD=/sdcard/Android/data/$PKG/files
A="${META_OPT_WORK:-$HOME}/qwen/phone_bench/adbq -s $SERIAL"; H=$(dirname "$(readlink -f "$0")"); R=/data/local/tmp/edb/ocr
OUT=${META_OPT_WORK:-$HOME}/qwen/phone_bench/dvfs/revision/livecam/$NAME; mkdir -p "$OUT"; cp "$TRIALS" "$OUT/trials.txt"
fg_ok() { $A shell "dumpsys activity activities | grep -m1 topResumedActivity" 2>/dev/null | grep -q "$PKG"; }
fg_ok || { echo "ABORT: open the capture app in the headset first"; exit 3; }
$A push $H/liveloop2 $H/latin_dict.txt $R/ > /dev/null && $A push $H/live_plan.txt $R/live_plan_run.txt > /dev/null
if [ "$RULE" != ocronly ]; then
  [ "$CFG" = opt ] && CONF="+stop_if" || CONF="orig"
  (cd "$(dirname "$(readlink -f "$0")")/../bench" && python3 -c "
import e2e_bench as eb
m, env, extra, tf, stop, lv = eb.CONFIGS['$CONF']
eb.start(m, env, extra); eb.read('0003.jpg', tf, stop); print('server up')") || { echo "server start failed"; exit 4; }
fi
echo "session $NAME: $(wc -l < "$TRIALS") trials, ${SECONDS_REC}s recording, ${DELAY_S}s to pick up, rule $RULE/$CFG"
while read -r SEQ P C; do
  [ -z "${SEQ:-}" ] && continue; [ "$SEQ" -lt "$START_AT" ] && continue
  fg_ok || { echo "$(date +%T) STOP: capture app not in front before trial $SEQ (resume with START_AT=$SEQ)"; exit 5; }
  D=$APPD/captures/$(printf p%03d $P)/$C; T=t$(printf %03d $SEQ)_p${P}_$C
  $A shell "rm -rf $D; mkdir -p $D"
  # loop first (it waits for f000.jpg), then the trigger
  $A shell "cd $R && (LIVE_DIR=$D LIVE_TRIAL=$T LIVE_SEQ=$SEQ LIVE_ANSWER=$APPD/answer.txt LD_LIBRARY_PATH=$R nohup taskset 3c ./liveloop2 PP-OCRv5_mobile_det.onnx latin_PP-OCRv5_mobile_rec.onnx latin_dict.txt live_plan_run.txt frames $RULE live_prefix_$CFG.json live_suffix_$CFG.json 8898 4 > livecam_$T.tsv 2> livecam_$T.err &)"
  sleep 1
  host_ms=$(date +%s%3N)
  $A shell "echo '$SEQ $P $C $SECONDS_REC $DELAY_S' > $APPD/control.tmp && mv $APPD/control.tmp $APPD/control.txt"
  echo "$(date +%T) trial $SEQ: product $P side $C"
  waited=0
  while $A shell "pidof liveloop2" > /dev/null 2>&1; do sleep 1; waited=$((waited+1)); [ $waited -gt $((DELAY_S+SECONDS_REC+60)) ] && { $A shell 'pkill -f "[l]iveloop2"'; echo "   loop timeout"; break; }; done
  sleep 2   # let the app finish frames.tsv
  $A pull $R/livecam_$T.tsv "$OUT/" > /dev/null 2>&1
  mkdir -p "$OUT/frames/$T"; $A pull $D/. "$OUT/frames/$T/" > /dev/null 2>&1
  printf "%s\t%s\t%s\t%s\t%s\n" $SEQ $P $C $T $host_ms >> "$OUT/trials_run.tsv"
  echo "   answer: $(grep -v '^#' "$OUT/livecam_$T.tsv" | tail -1 | cut -f3,4)"
done < "$TRIALS"
$A pull $APPD/shown.tsv "$OUT/" > /dev/null 2>&1
echo "$(date +%T) SESSION_END $NAME"
