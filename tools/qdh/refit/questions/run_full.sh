#!/bin/bash
# Full 125-question MMLU-Pro comparison, three arms, one run each, on 8095 (expert-donor build).
# plain: donor off (STRATA_QDH_ROW=''); old: share rows, old maps in share/; new: share rows, new L14 reply-text map
# installed into share/ (L18 keeps the old map - there is no new L18 map).
set -u
J=/root/.claude/jobs/743230e4/tmp; D=$J/qrun; C=/home/Projects/serving/8095-control; Q=/home/Projects/serving/qwen4-heretic-pack; R=/home/Projects/qdh-m2m/refit
[ -f $R/think/a14_b15_ret_W.npy ] || { echo "FULL_FAILED: no new map"; exit 1; }
# backups (idempotent)
[ -d $D/share.bak30 ] || \cp -a $C/share $D/share.bak30
[ -d $D/learned.bak30 ] || \cp -a $Q/learned $D/learned.bak30
[ -f $D/online-tune.bak30 ] || \cp -a $Q/pack/online-tune.txt $D/online-tune.bak30
[ -f $D/extra_env.orig30 ] || \cp -a $C/q4_extra_env.json $D/extra_env.orig30
for a in plain old new; do [ -f $D/$a.prev75.json ] || \cp -a $D/$a.json $D/$a.prev75.json; done
# fresh outputs
rm -f $D/plain.json $D/old.json $D/new.json
stop() { unit=$(grep -oE "strata-lan-[0-9]+" $C/lan_server.info | head -1); systemctl stop $unit.scope; sleep 5; }
start() { (cd $C && flock -o 8095.lock timeout 900 bash seq_step/host_start_capture.sh > $D/start_full.out 2>&1); curl -sf -m 5 http://127.0.0.1:8095/health >/dev/null; }
old_maps() { \cp -f $D/share.bak30/a14_b15_ret_*.npy $C/share/; }
new_maps() { \cp -f $R/think/a14_b15_ret_*.npy $C/share/; }
restore() {
  \cp -f $D/old.spec $C/share/share.spec; old_maps; \cp -f $D/extra_env.orig30 $C/q4_extra_env.json
  stop
  \cp -a $D/learned.bak30/. $Q/learned/; \cp -a $D/online-tune.bak30 $Q/pack/online-tune.txt
  start && echo "FULL_RESTORED: 8095 back on the expert-donor build with the old maps" || echo "FULL_FAILED: restore"; echo FULL_DONE
}
trap restore EXIT
for arm in plain old new; do
  case $arm in
    plain) \cp -f $D/extra_env.orig30 $C/q4_extra_env.json
           python3 -c "import json; p='$C/q4_extra_env.json'; d=json.load(open(p)); d['STRATA_QDH_ROW']=''; json.dump(d,open(p,'w'))" ;;
    old)   \cp -f $D/extra_env.orig30 $C/q4_extra_env.json; old_maps ;;
    new)   \cp -f $D/extra_env.orig30 $C/q4_extra_env.json; new_maps ;;
  esac
  \cp -f $D/old.spec $C/share/share.spec
  stop
  rm -f $Q/prompt-cache/*.bin $Q/prompt-cache/*.json
  start || { echo "FULL_FAILED: start $arm"; exit 1; }
  echo "FULL_ARM_START $arm $(date +%H:%M:%S)"
  for block in 0 1 2 3 4; do
    python3 -u $D/ask.py $arm $block || { echo "FULL_FAILED: ask $arm block $block"; exit 1; }
  done
  echo "FULL_ARM_DONE $arm $(date +%H:%M:%S)"
  python3 $D/score_full.py || true
done