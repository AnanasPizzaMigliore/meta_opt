#!/bin/bash
# Keep an XR app in front during a session: every 10 s, if another activity is in front, bring the app's existing
# task back (am start reuses the running process, so the scene is kept); re-assert the proximity override every
# 5 min. Every action is logged with the headset clock so affected seconds can be excluded. Stops at SESSION_END.
#   SERIAL=... setsid nohup ./keep_front.sh <session log> > keep_front.log 2>&1 &
LOG=${1:?session log}; SERIAL=${SERIAL:?}; A="$HOME/qwen/phone_bench/adbq -s $SERIAL"
ACT=${ACT:-com.meta.curio.toybox/com.unity3d.player.UnityPlayerActivity}; APP=${ACT%%/*}; n=0
while ! grep -q SESSION_END "$LOG"; do
  f=$($A shell "dumpsys activity activities | grep -m1 'ResumedActivity:'" 2>/dev/null | tr -d '\r')
  if [ -n "$f" ] && ! grep -q "$APP" <<<"$f"; then
    t=$($A shell 'n=$(date +%s%N); echo ${n%??????}' 2>/dev/null | tr -d '\r')
    echo "$(date +%T) dev_ms=$t NOT IN FRONT: $f -> bringing $APP back"
    $A shell "am start -n $ACT" > /dev/null 2>&1
  fi
  n=$((n+1)); [ $((n % 30)) = 0 ] && $A shell "am broadcast -a com.oculus.vrpowermanager.prox_close > /dev/null" 2>/dev/null
  sleep 10
done
echo "$(date +%T) session ended, keeper stops"
