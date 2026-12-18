#!/bin/bash
# PLE patch sensitivity on the real RCO 35B: stops 8095, runs the exact scorer (5 texts x 1000 tokens) with no patch flag, an EMPTY patch and
# random patches of 3 sizes on 75 positions, then restores 8095.  CPU experts, nothing learned or saved in the live folders.
T=/root/.claude/jobs/743230e4/tmp
O=$T/ngram_sens; mkdir -p $O/arms $O/patches; LOG=$O/progress_ctl.txt; : > $LOG
NB=/home/Projects/hotrod/Strata-ngram-mem/build-cuda
PT=$T/pp/ple_patch_tool; M=/home/Projects/models/qwen4-35b-a3b-gsq-rco
Q=/home/Projects/hotrod/Strata-ngram-mem/tools/quant_quality.py
IDS=/home/Projects/hotrod/Strata-q4/data/quant_quality/v1/set.ids.json
TPL=/home/Projects/serving/keep/qdh/l0_select/cfg.json
WRAP="systemd-run --scope -q -p MemoryMax=29G -p MemorySwapMax=0"
say() { echo "$(date +%H:%M:%S) $*" | tee -a $LOG; }
[ -x $NB/strata ] && [ -x $PT ] || { echo "engine or tool missing"; exit 1; }
exec 9> $T/8095.lock; flock 9
restored=0
restore() {
  [ $restored = 1 ] && return; restored=1
  Q4_NOFLAG=1 bash $T/start_8095_q4model.sh 9>&- > $O/restore.txt 2>&1
  say "8095 restored: $(head -1 $O/restore.txt | cut -c1-40)"; flock -u 9; touch $O/DONE_CTL
}
trap restore EXIT
cp -p /home/Projects/serving/qwen4-rco-pack/bin/build-cuda/libstrata_kq.so $NB/libstrata_kq.so
M2=$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
mk() { $PT make --shard1 $M2-00001-of-00002.gguf --table $M2-00002-of-00002.gguf --tokens $O/seg_tokens.txt "$@" 2>> $LOG; }
mk --per-seg 15 --scale 0 --out $O/patches/zero.strplep --positions $O/pos_zero.txt
mk --per-seg 15 --scale 0.0001 --out $O/patches/s1e-4.strplep --positions $O/pos_1e-4.txt
mk --per-seg 1 --scale 0.3 --out $O/patches/five.strplep --positions $O/pos_five.txt
say "stopping 8095"; bash $T/stop_8095.sh > /dev/null 2>&1
mkcfg() {   # name, extra args...
  local N=$1; shift
  python3 -I - "$TPL" "$O/arms/$N.cfg.json" "$NB" "$O" "$@" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1])); B = sys.argv[3]; O = sys.argv[4]
M = "/home/Projects/models/qwen4-35b-a3b-gsq-rco"; S = "/home/Projects/serving"
c["exe"] = B + "/strata"; c["lib_dirs"] = [B]
c["args"] = ["--pack", S + "/qwen4-rco-pack/pack_hcbf16", "--native", M + "/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
             "--expert-cache", "auto", "--prefill", "auto:16384", "--max-context", "262144", "--kv", "int8",
             "--expert-profile", S + "/qwen4-rco-pack/learned/profile-empty.bin", "--mtp", S + "/qwen4-pack/mtp-rt", "--spec", "4",
             "--adapt-every", "1", "--adapt-swaps", "64", "--kv-grow", "--spec-min-p", "0.5",
             "--expert-profile-save", O + "/profile-unused.bin"] + sys.argv[5:]
json.dump(c, open(sys.argv[2], "w"), indent=1)
PYEOF
}
run_arm() {   # name, extra args...
  local N=$1; mkdir -p $O/arms/$N; mkcfg "$@"
  t0=$(date +%s)
  python3 $Q run --config $O/arms/$N.cfg.json --ids $IDS --out $O/arms/$N/run.tsv --wrap "$WRAP" > $O/arms/$N/scorer.log 2>&1
  say "arm $N rc=$? ($(( $(date +%s) - t0 )) s): $(tail -1 $O/arms/$N/scorer.log | cut -c1-80)"
  grep -a "ple-patch" $O/arms/$N/run.tsv.stderr.txt 2>/dev/null | head -1 | cut -c1-200 | tee -a $LOG
}
run_arm zero --ple-patch $O/patches/zero.strplep
run_arm s1e-4 --ple-patch $O/patches/s1e-4.strplep
run_arm five --ple-patch $O/patches/five.strplep
say "controls done"
