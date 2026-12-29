J=/root/.claude/jobs/743230e4/tmp; D=$J/qrun; C=/home/Projects/serving/8095-control; Q=/home/Projects/serving/qwen4-heretic-pack; R=/home/Projects/qdh-m2m/refit
[ -f $R/think/a14_b15_ret_W.npy ] || { echo "QRUN_FAILED: the refit saved no new map (old and new would be the same)"; exit 1; }
\cp -a $C/share/share.spec $D/old.spec
sed "s#^bwd_\(W\|in_mean\|out_mean\) $C/share/a14_b15_ret_#bwd_\1 $R/think/a14_b15_ret_#" $D/old.spec > $D/new.spec
[ "$(diff $D/old.spec $D/new.spec | grep -c '^>')" = 3 ] || { echo "QRUN_FAILED: spec edit"; exit 1; }
rm -rf $D/learned.bak; \cp -a $Q/learned $D/learned.bak; \cp -a $Q/pack/online-tune.txt $D/online-tune.bak
stop() { unit=$(grep -oE "strata-lan-[0-9]+" $C/lan_server.info | head -1); systemctl stop $unit.scope; sleep 5; }
start() { (cd $C && flock -o 8095.lock timeout 900 bash seq_step/host_start_capture.sh > $D/start.out 2>&1); curl -sf -m 5 http://127.0.0.1:8095/health >/dev/null; }
restore() {
  \cp -f $D/old.spec $C/share/share.spec; stop
  \cp -a $D/learned.bak/. $Q/learned/; \cp -a $D/online-tune.bak $Q/pack/online-tune.txt
  start && echo "8095 back on its old maps" || echo "QRUN_FAILED: restore"; echo QRUN_DONE
}
trap restore EXIT
for block in 0 1 2 3 4; do
  for arm in old new; do
    \cp -f $D/$arm.spec $C/share/share.spec; stop
    rm -f $Q/prompt-cache/*.bin $Q/prompt-cache/*.json      # nothing carried from the other maps
    start || { echo "QRUN_FAILED: start"; exit 1; }
    python3 -u $D/ask.py $arm $block || { echo "QRUN_FAILED: ask"; exit 1; }
  done
  python3 $D/score.py
done
