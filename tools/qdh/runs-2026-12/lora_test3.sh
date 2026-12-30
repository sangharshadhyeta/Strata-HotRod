#!/bin/bash
# LoRA step 2 GPU tests. Takes the 8095 lock, stops 8095, restores serving as l0_select.sh does.
#  (test 2: both arms start the online tuner fresh)
#  1. proj_lora_parity_test (CUDA, GPU vs CPU reference)
#  2. exact scorer arms on the Unsloth 35B (5 texts): M_main (main engine, no flag) | L_off (lora build, no flag) -> must be byte-identical
#     L_scale0 (--lora peft:0) -> identical to L_off | L_peft | L_gguf (same synthetic weights, two formats) -> identical to each other, different from L_off
T=/root/.claude/jobs/743230e4/tmp
O=/mnt/nvme/strata-data/qdh/lora_test3; mkdir -p $O/arms $O/fix; LOG=$O/progress.txt; : > $LOG
LB=/home/Projects/hotrod/Strata-lora/build-cuda
MB=/home/Projects/hotrod/Strata-geo-main/build-cuda
Q=/home/Projects/hotrod/Strata-q4/tools/quant_quality.py
IDS=/home/Projects/hotrod/Strata-q4/data/quant_quality/v1/set.ids.json
SRC_CFG=/mnt/nvme/strata-data/qdh/l0_select/cfg.json
WRAP="systemd-run --scope -q -p MemoryMax=29G -p MemorySwapMax=0"
say() { echo "$(date +%H:%M:%S) $*" | tee -a $LOG; }
exec 9> $T/8095.lock; flock 9
PACK_FILES="/mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/prefill-chunk.txt"
mkdir -p $O/pack_state_before; for f in $PACK_FILES; do [ -f "$f" ] && cp -p "$f" "$O/pack_state_before/$(echo "$f" | tr / _)"; done
command cp -f $T/q4_variant.json $O/q4_variant.before.json; command cp -f $T/q4_extra_env.json $O/q4_extra_env.before.json
restored=0
restore() {
  [ $restored = 1 ] && return; restored=1
  [ -f $O/online-tune.aside ] && cp -f $O/online-tune.aside /mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt
  for f in $PACK_FILES; do b="$O/pack_state_before/$(echo "$f" | tr / _)"; [ -f "$b" ] && ! cmp -s "$b" "$f" && cp -p "$b" "$f" && say "put back $f"; done
  command cp -f $O/q4_variant.before.json $T/q4_variant.json; command cp -f $O/q4_extra_env.before.json $T/q4_extra_env.json
  Q4_NOFLAG=1 bash <(sed '/rm -f/d' $T/start_8095_q4model.sh) 9>&- > $O/restore.txt 2>&1
  say "8095 restored: $(head -1 $O/restore.txt | cut -c1-30)"; flock -u 9; touch $O/DONE
}
trap restore EXIT
say "stopping 8095"; bash $T/stop_8095.sh > /dev/null 2>&1

mkdir -p $O/fix
SRCF=/mnt/nvme/strata-data/qdh/lora_test/fix/peft
python3 -I $T/lora_subset.py $SRCF $O/fix/qsa "self_attn" | tee -a $LOG
python3 -I $T/lora_subset.py $SRCF $O/fix/shared "shared_expert" | tee -a $LOG
python3 -I $T/lora_subset.py $SRCF $O/fix/gdn3 "in_proj_qkv,in_proj_z,out_proj" | tee -a $LOG
python3 -I $T/lora_subset.py $SRCF $O/fix/gdnab "in_proj_a,in_proj_b" | tee -a $LOG
TUNE=/mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt
cp -p $TUNE $O/online-tune.aside
mkcfg() {   # name, build dir, extra args...
  local N=$1 B=$2; shift 2
  python3 -I - "$SRC_CFG" "$O/arms/$N.cfg.json" "$B" "$@" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); B = sys.argv[3]
c["exe"] = B + "/strata"; c["lib_dirs"] = [B]
c["args"] = c["args"] + sys.argv[4:]
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
}
run_arm() {   # name, build dir, extra args...
  local N=$1; mkdir -p $O/arms/$N; mkcfg "$@"
  t0=$(date +%s)
  python3 $Q run --config $O/arms/$N.cfg.json --ids $IDS --out $O/arms/$N/run.tsv --wrap "$WRAP" > $O/arms/$N/scorer.log 2>&1
  say "arm $N rc=$? ($(( $(date +%s) - t0 )) s) $(grep -a -m1 -i 'lora' $O/arms/$N/scorer.log | cut -c1-140)"
}
for arm_tune in 1; do :; done
for g in qsa shared gdn3 gdnab; do run_arm S_$g $LB --lora $O/fix/$g:0; done
python3 -I - $O <<'PY' > $O/summary.txt 2>&1
import sys, hashlib, os
sys.path.insert(0, "/home/Projects/hotrod/Strata-q4/tools")
import quant_quality as Q
O = sys.argv[1]
def h(a):
    p = f"{O}/arms/{a}/run.tsv"
    return hashlib.sha1(open(p, "rb").read()).hexdigest()[:12] if os.path.exists(p) else None
def stats(a, b):
    ra, rb = Q.read_run(f"{O}/arms/{a}/run.tsv"), Q.read_run(f"{O}/arms/{b}/run.tsv")
    n = d = 0; mx = 0.0
    for seg in ra:
        for pos, (t, lp, _, _) in ra[seg].items():
            if pos in rb[seg]:
                x = abs(rb[seg][pos][1] - lp); n += 1; d += x; mx = max(mx, x)
    return n, d / max(n, 1), mx
print("reference (no adapter, run 1):", open("/mnt/nvme/strata-data/qdh/lora_test2/summary.txt").read().split()[1])
for a in ("S_qsa","S_shared","S_gdn3","S_gdnab"): print(a, h(a))
for a, b in ():
    pass
import shutil
for g in ('S_qsa','S_shared','S_gdn3','S_gdnab'):
    ref = '/mnt/nvme/strata-data/qdh/lora_test2/arms/F_off/run.tsv'
    cur = f'{O}/arms/{g}/run.tsv'
    try:
        ra, rb = Q.read_run(ref), Q.read_run(cur); n=d=0; mx=0.0
        for seg in ra:
            for pos,(t,lp,_,_) in ra[seg].items():
                if pos in rb[seg]:
                    x=abs(rb[seg][pos][1]-lp); n+=1; d+=x; mx=max(mx,x)
        same = open(ref,'rb').read()==open(cur,'rb').read()
        print(f'{g} (scale 0) vs no adapter: byte-identical={same}  positions {n}  mean|dlogp| {d/max(n,1):.6f}  max {mx:.5f}')
    except Exception as e: print(g,'error',e)
for a, b in ():
    try: n, m, mx = stats(a, b); print(f"{a} vs {b}: byte-identical={h(a)==h(b)}  positions {n}  mean|dlogp| {m:.6f}  max {mx:.5f}")
    except Exception as e: print(a, b, "error", e)
PY
say "summary written"
