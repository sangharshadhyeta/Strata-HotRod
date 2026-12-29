J=/root/.claude/jobs/743230e4/tmp; D=$J/qrun; C=/home/Projects/serving/8095-control; Q=/home/Projects/serving/qwen4-heretic-pack
[ "$(ss -Htn state established '( sport = :8095 )' | wc -l)" = 0 ] || { echo "PLAIN_FAILED: 8095 busy"; exit 1; }
\cp -a $C/q4_extra_env.json $D/extra_env.orig
rm -rf $D/learned.bak; \cp -a $Q/learned $D/learned.bak; \cp -a $Q/pack/online-tune.txt $D/online-tune.bak
stop() { unit=$(grep -oE "strata-lan-[0-9]+" $C/lan_server.info | head -1); systemctl stop $unit.scope; sleep 5; }
start() { (cd $C && flock -o 8095.lock timeout 900 bash seq_step/host_start_capture.sh > $D/start.out 2>&1); curl -sf -m 5 http://127.0.0.1:8095/health >/dev/null; }
restore() {
  \cp -f $D/extra_env.orig $C/q4_extra_env.json; stop
  \cp -a $D/learned.bak/. $Q/learned/; \cp -a $D/online-tune.bak $Q/pack/online-tune.txt
  start && echo "8095 back with the donor" || echo "PLAIN_FAILED: restore"; echo PLAIN_DONE
}
trap restore EXIT
python3 -c "
import json; p='$C/q4_extra_env.json'; d=json.load(open(p)); d['STRATA_QDH_ROW']=''; json.dump(d,open(p,'w'))"
stop; rm -f $Q/prompt-cache/*.bin $Q/prompt-cache/*.json
start || { echo "PLAIN_FAILED: start"; exit 1; }
n0=$(grep -c "strata qdh share" $C/lan_server.log)
python3 -u $D/ask.py plain -1 || echo "PLAIN_FAILED: ask"
echo "PLAIN_DONOR_LINES $(( $(grep -c 'strata qdh share' $C/lan_server.log) - n0 ))"
