#!/bin/bash
# QFN teacher last-layer residual on the five expert-train texts, then the teacher-side match (tools/expert_train/match.py, --device cuda).
# WRITTEN, NOT RUN. Run only when the GPU is free and the owner says go: it takes 8095.lock, stops 8095 and restores it at the end.
#
# Per text (one engine start each, the raw trace deleted after its check): the QFN engine of router/grad1/qfn_grad1_cfg.json with the
# 35B recording's GRAD switches (STRATA_ROUTER_TRACE_GRAD=1, PREFILL=1, PREFILL_EVERY=1; MIXPART off as in the 35B grad1 recipe), the
# text's 999 token ids as GEN 1 (kd_data.py stdin protocol), then the last layer's GRADF residual kept as text_<seg>.npz (R, tok, pos).
# Learned-profile paths point at copies under $OUT; the packs' small learned-state files are saved and put back (as l0_select.sh).
# New files: five text files (about 0.2 GB), the teacher head cache (1.27 GB), one raw trace at a time (about 0.25 GB, deleted).
# Free-space gates before every write; refuses above 2 GB of new files.
#
# Usage: qfn_lastlayer_rec.sh          (the whole run: record, head cache, match on cuda, restore 8095)
set -u
T=/root/.claude/jobs/743230e4/tmp
HERE=/home/Projects/hotrod/Strata-expert-train/tools/expert_train
KD=$HERE/kd
TEXTS=/mnt/nvme/strata-data/qdh/expert-train/texts
OUT=/mnt/nvme/strata-data/qdh/expert-train/qfn_lastlayer
SRC_CFG=/mnt/nvme/strata-data/qdh/router/grad1/qfn_grad1_cfg.json
PROFILE_SRC=/mnt/nvme/strata-data/qdh/rco/mainq4_check/qfn_learned/expert-profile.bin
# QFN shard 2 holds output.weight, output_hc_* and blk.0 (shard 1 has no tensors; the 35B file is one piece)
QGGUF=/mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf
SGGUF=/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
SHEAD=/mnt/nvme/strata-data/qdh/expert-train/head_f16.bin
PY_CPU=/usr/bin/python3                                   # numpy, gguf; the engine is a child of this process (no CUDA_VISIBLE_DEVICES here)
PY_CUDA=/home/Projects/hotrod/torch-cuda-venv/bin/python  # CUDA torch 2.8.0+cu128 (no gguf package in it: PYTHONPATH below)
GGUFPY=/home/Projects/llama.cpp/gguf-py:/root/.claude/jobs/743230e4/tmp/pyshim   # gguf, plus yaml alone (system python 3.9) - nothing installed
WRAP="systemd-run --scope -q -p MemoryMax=29G -p MemorySwapMax=0"
SEGS="code docs english multilingual agent"
PACK_FILES="/mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/prefill-chunk.txt"

mkdir -p "$OUT/cfg" "$OUT/learned" "$OUT/raw" "$OUT/texts" "$OUT/match" "$OUT/pack_state_before"
LOG=$OUT/progress.txt
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

# free space in GB (integer, rounded down) on the volume of $OUT; refuses when fewer than $1 GB are free
need_gb() {
  local FREE; FREE=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc 0-9)
  [ "${FREE:-0}" -ge "$1" ] || { say "refusing: need $1 GB free, have ${FREE:-0} GB"; exit 1; }
}
# new files under this folder must stay under 2 GB
size_gate() {
  local SZ; SZ=$(du -sb "$OUT" | cut -f1)
  [ "$SZ" -lt 2000000000 ] || { say "refusing: $OUT holds $SZ bytes (2 GB limit)"; exit 1; }
}

# ---- 8095: take the lock, save the serving files, stop it (as l0_select.sh)
exec 9> $T/8095.lock; flock 9
for f in $PACK_FILES; do cp -p "$f" "$OUT/pack_state_before/$(echo "$f" | tr / _)"; done
command cp -f $T/q4_variant.json $OUT/q4_variant.before.json
command cp -f $T/q4_extra_env.json $OUT/q4_extra_env.before.json
restored=0
restore() {   # the serving config back, exactly as l0_select.sh does (once)
  [ $restored = 1 ] && return
  restored=1
  for f in $PACK_FILES; do
    b="$OUT/pack_state_before/$(echo "$f" | tr / _)"
    if [ -f "$b" ] && ! cmp -s "$b" "$f"; then cp -p "$b" "$f"; say "put back $f"; fi
  done
  command cp -f $OUT/q4_variant.before.json $T/q4_variant.json
  command cp -f $OUT/q4_extra_env.before.json $T/q4_extra_env.json
  Q4_NOFLAG=1 bash $T/start_8095_q4model.sh > $OUT/restore.txt 2>&1
  say "8095 restored: $(head -1 $OUT/restore.txt | cut -c1-30)"
  flock -u 9
}
trap restore EXIT
say "stopping 8095"
bash $T/stop_8095.sh > /dev/null 2>&1

# ---- the engine config: the grad1 QFN config with its learned-profile path moved to a copy under $OUT
need_gb 2
cp -p "$PROFILE_SRC" "$OUT/learned/expert-profile.bin"
$PY_CPU - "$SRC_CFG" "$OUT/cfg/qfn_last_cfg.json" "$OUT/learned/expert-profile.bin" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
a = c["args"]
k = a.index("--expert-profile"); a[k + 1] = sys.argv[3]
if "--expert-profile-save" in a:
    k = a.index("--expert-profile-save"); del a[k:k + 2]
c["args"] = a
c["env"].pop("STRATA_ROUTER_TRACE_MIXPART", None)
c["env"]["STRATA_ROUTER_TRACE_GRAD"] = "1"
json.dump(c, open(sys.argv[2], "w"), indent=1)
print("cfg written:", sys.argv[2])
EOF
[ $? = 0 ] || { say "config step failed"; exit 1; }

# ---- 1. the QFN last-layer residual, one text at a time (one engine start each)
for seg in $SEGS; do
  if [ -f "$OUT/texts/text_$seg.npz" ]; then   # extracted and checked earlier: its raw trace goes too (the rule: delete after the check)
    [ -f "$OUT/raw/qfn_$seg.rtr2" ] && rm -f "$OUT/raw/qfn_$seg.rtr2" && say "text $seg: raw trace deleted (already extracted)"
    say "text $seg already present, skipped"; continue
  fi
  need_gb 1; size_gate
  RAW=$OUT/raw/qfn_$seg.rtr2
  t0=$(date +%s)
  # reuse a trace whose record finished (the engine said DONE); otherwise record it
  if [ -f "$RAW" ] && grep -q "engine said: DONE" "$OUT/raw/record_$seg.log" 2>/dev/null; then
    say "text $seg: reusing the recorded trace $RAW"
  else
    $WRAP $PY_CPU $KD/qfn_lastlayer.py record --cfg $OUT/cfg/qfn_last_cfg.json --ids-npz $TEXTS/text_$seg.npz --trace $RAW \
      > $OUT/raw/record_$seg.log 2>&1 || { say "record $seg FAILED (see $OUT/raw/record_$seg.log; trace kept if any)"; exit 1; }
  fi
  # the teacher readout check on CPU (head on R vs the true next tokens; the engine's readout must give a sane CE, not chance)
  if [ ! -f "$OUT/raw/head_check_$seg.json" ]; then
    systemd-run --scope -q -p MemoryMax=1500M -p MemorySwapMax=0 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      PYTHONPATH=$GGUFPY $PY_CPU $KD/qfn_lastlayer.py check --trace $RAW --gguf $QGGUF --student-npz $TEXTS/text_$seg.npz \
      --json $OUT/raw/head_check_$seg.json > $OUT/raw/check_$seg.log 2>&1 || { say "readout check $seg FAILED (trace kept)"; exit 1; }
  fi
  CE=$($PY_CPU -c "import json;print(json.load(open('$OUT/raw/head_check_$seg.json'))['variants']['engine_hc_read']['ce_mean'])")
  $PY_CPU -c "import sys;sys.exit(0 if float('$CE') < 6.0 else 1)" || { say "readout check $seg: CE $CE nats (not sane): stopped before the match"; exit 1; }
  say "text $seg readout check: engine HC read CE $CE nats/token"
  PYTHONPATH=$GGUFPY $PY_CPU $KD/qfn_lastlayer.py extract --trace $RAW --gguf $QGGUF --student-npz $TEXTS/text_$seg.npz \
    --out $OUT/texts/text_$seg.npz --delete-trace > $OUT/raw/extract_$seg.log 2>&1 \
    || { say "extract $seg FAILED (trace kept at $RAW)"; exit 1; }
  echo "record+extract $seg secs=$(( $(date +%s) - t0 ))" >> $OUT/timing.txt
  say "text $seg done: $(tail -1 $OUT/raw/extract_$seg.log | cut -c1-120)"
done

# ---- 2. the teacher head: QFN output.weight as float16 (free-space gate first: about 1.27 GB)
need_gb 2; size_gate
if [ ! -f "$OUT/head_qfn_f16.bin" ]; then
  PYTHONPATH=$GGUFPY $PY_CPU $KD/qfn_lastlayer.py head --gguf $QGGUF --out $OUT/head_qfn_f16.bin > $OUT/head.log 2>&1 || { say "head cache FAILED"; exit 1; }
fi
HB=$(stat -c %s "$OUT/head_qfn_f16.bin"); [ "$HB" = 1271398400 ] || { say "head cache has $HB bytes, want 1271398400 (248320 x 2560 x 2)"; exit 1; }
say "teacher head cache written"

# ---- 3. the match on the GPU, 8095 still stopped (its GPU is free now)
# gguf comes from PYTHONPATH (no install); the import is checked on the CPU first
if ! CUDA_VISIBLE_DEVICES= PYTHONPATH=$GGUFPY $PY_CUDA -c "import gguf, torch, numpy; print('gguf', gguf.__file__, 'torch', torch.__version__)" > $OUT/match_import.txt 2>&1; then
  say "import check failed: $(tail -1 $OUT/match_import.txt)"; exit 1
fi
say "import check ok: $(tail -1 $OUT/match_import.txt | cut -c1-100)"
t0=$(date +%s)
PYTHONPATH=$GGUFPY $PY_CUDA $HERE/match.py run \
  --student-texts $TEXTS --teacher-texts $OUT/texts \
  --student-head $SHEAD --teacher-head $OUT/head_qfn_f16.bin \
  --student-gguf $SGGUF --teacher-gguf $QGGUF \
  --device cuda --chunk 1024 --out $OUT/match > $OUT/match/run.log 2>&1
rc=$?
echo "match cuda rc=$rc secs=$(( $(date +%s) - t0 ))" >> $OUT/timing.txt
say "match finished rc=$rc (log $OUT/match/run.log, result $OUT/match/result.json)"

# ---- 4. restore runs from the EXIT trap (8095 back to its serving files)
say "done"
