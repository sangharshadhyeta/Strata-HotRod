J=/root/.claude/jobs/743230e4/tmp; N=$J/nw; C=/home/Projects/serving/8095-control; Q=/home/Projects/serving/qwen4-heretic-pack
[ "$(ss -Htn state established '( sport = :8095 )' | wc -l)" = 0 ] || { echo "8095 busy, not touching it"; exit 1; }
\cp -a $Q/learned $N/learned.bak; \cp -a $Q/pack/online-tune.txt $N/online-tune.bak
unit=$(grep -oE "strata-lan-[0-9]+" $C/lan_server.info | head -1); systemctl stop $unit.scope && echo "8095 stopped"; sleep 5
for arm in A_off B_rule C_forced D_shuffled; do
  row=""; [ $arm = A_off ] || row="--row $N/$arm.spec"
  systemd-run --scope --quiet --unit=nw-$arm -p MemoryMax=28G -p MemorySwapMax=0 timeout 2400 /home/Projects/hotrod/Strata/.venv/bin/python /home/Projects/hotrod/Strata-living-model/tools/qdh/ds_serve.py gen --config $N/cfg.json --segs $N/segs.json --out $N --name $arm $row > $N/$arm.log 2>&1
  echo "$arm exit $? : $(tail -1 $N/$arm.log | cut -c1-150)"
  [ $arm = A_off ] && [ ! -f $N/$arm.seg.json ] && break
done
\cp -a $N/learned.bak/. $Q/learned/; \cp -a $N/online-tune.bak $Q/pack/online-tune.txt; rm -rf $N/learned.bak
(cd $C && flock -o 8095.lock timeout 900 bash seq_step/host_start_capture.sh > $J/start8095.out 2>&1); tail -1 $J/start8095.out | cut -c1-120
