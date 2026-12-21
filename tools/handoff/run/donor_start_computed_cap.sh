#!/bin/bash
# DeepSeek donor on 8102 (its own process, Strata-ds server.py), the same args and env as relay_live_run2.sh plus the sequential facts:
# STRATA_ROUTE_WMAX=0.2: sweep 21 Dec: without it the donor degenerated (loops, wrong strawberry); with it 5/5 clean at the same speed
# private slot dir (SAVEKEPT/ADOPT), SLOT_KEEP, SLOT_MIN 1 (the head is the template start, 2 tokens: a larger minimum refuses its SAVEKEPT), kv-grow on (no --no-kv-grow), reserve 700 MiB.
T=/root/.claude/jobs/743230e4/tmp; D=$T/duo; SR=$T/seq_real
BIN=${DONOR_BIN:-$D/build_donor/strata-dsv41}
cp -pf $BIN $SR/strata_dsv41_seq
CFG_EXTRA="{\"slot_save_path\": \"/mnt/nvme/strata-data/transfer/seq_real_slots/d\", \"kv_grow\": true}"
EXTRA_ARGS="--reserve-mib 700 --vram-experts 0.5"   # no --arena-max-mib: it makes the arena non-elastic on this pack (s2: /v1/vram refused)
EXTRA_ENV="STRATA_ROUTE_WMAX=0.2,DS4_RING=0,DS4_LEND=0,DS4_DENSE_RING=5,DS4_TRACE=$SR/donor_trace.txt,DS4_TRACE_FLUSH=1,STRATA_PREFILL_STANDIN=1,STRATA_ROUTE_RESIDENT_RANKS=0,STRATA_ROUTE_RESIDENT_EDGE=100,STRATA_ROUTE_BUDGET=1000,STRATA_DS4_SLOT_MIN=1,STRATA_DS4_SLOT_KEEP=1,STRATA_DS4_SLOT_DIR=/mnt/nvme/strata-data/transfer/seq_real_slots/d,DS4_ARENA_BANDS=1"
# the donor config: the base config's name and pack; its engine is the copy above
SROOT=/home/Projects/hotrod/Strata-ds CFG=$T/ds1214_serve_cfg.json EXE=$SR/strata_dsv41_seq MAX_CONTEXT=65536 MEM_CAP_MIB=$(awk "/MemAvailable/{a=\$2} /MemTotal/{t=\$2} END{print int((a-0.08*t)/1024)}" /proc/meminfo) \
  CFG_EXTRA="$CFG_EXTRA" EXTRA_ARGS="$EXTRA_ARGS" EXTRA_ENV="$EXTRA_ENV" timeout 60 /home/Projects/hotrod/Strata/.venv/bin/python $D/donor_launch.py
