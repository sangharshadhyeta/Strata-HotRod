#!/bin/bash
# Watches a running hotrod-duo server and appends one timestamped line per failure to a notes file (tail it, or point a monitor at it).
# Sources: the server log (step failures, donor launcher exits, tracebacks, engine deaths, out-of-memory, CUDA errors), the donor launcher and
# donor server logs, the health route (down / up again) and the kernel log (OOM kills).
#   DUO_HOST_LOG=/path/to/host.out  [DUO_DONOR_LOGS="/path/a.log /path/b.out"]  [DUO_PORT=8095]  [DUO_NOTES=/path/crash_notes.log]  tools/duo/watch_server.sh
STATE=${DUO_STATE:-$(cd "$(dirname "$0")/../.." && pwd)/.duo-state}
HOST_LOG=${DUO_HOST_LOG:-$STATE/host.out}
DONOR_LOGS=${DUO_DONOR_LOGS:-"$STATE/donor_launch.log $STATE/donor_server.out"}
PORT=${DUO_PORT:-8095}
N=${DUO_NOTES:-$STATE/crash_notes.log}
mkdir -p "$(dirname "$N")"
note() { echo "$(date +%F\ %T) $*" >> "$N"; }
note "watcher started (pid $$, port $PORT)"
PAT='step: failed|launcher exited|launcher did not|Traceback|EngineDied|engine died|engine exited|was ended|non-finite|did not unload|refused the request|did not answer|the host reload after|cleanup reload|MemoryError|cudaMalloc|CUDA error|out of memory|Out of memory|oom-kill|Killed process|ModuleNotFoundError|donor stop failed|the donor exited before|the donor did not answer'
( tail -q -n0 -F "$HOST_LOG" $DONOR_LOGS 2>/dev/null | grep -a --line-buffered -E "$PAT" | while IFS= read -r l; do note "LOG: ${l:0:300}"; done ) &
( last=""; while true; do n=$(dmesg 2>/dev/null | grep -a -i -E "out of memory|oom-kill|killed process" | tail -1); [ -n "$n" ] && [ "$n" != "$last" ] && { [ -n "$last" ] && note "KERNEL: ${n:0:250}"; last="$n"; }; sleep 15; done ) &
state=up; fails=0
while true; do
  if curl -s -m 4 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status"'; then
    [ "$state" = down ] && note "server UP again after being down"; state=up; fails=0
  else
    fails=$((fails+1)); [ $fails -eq 2 ] && [ "$state" = up ] && { state=down; note "server DOWN (health did not answer twice)"; }
  fi
  sleep 10
done
