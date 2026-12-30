#!/bin/bash
# Shared helpers for the QDH gate scripts (tools/qdh/gate/). SOURCED, never run on its own.
#
# Rules every gate script follows (the owner's, 14 Dec, and 15 Dec for learned state):
#   - 8095 lock (OWNER RULE, 15 Dec): either a test runs on 8095 or it serves.  The lock ($T/8095.lock, fd 9) is held ONLY
#     around the GPU part of a script: take_lock at its start, then builds, engine starts and requests, then gpu_done.
#     gpu_done runs the end-of-GPU sequence once (stop an open arm, learned_before_serving, restore_serving, learned_end)
#     and closes fd 9.  Offline analysis comes after gpu_done, without the lock, beside the running server.  Scripts with
#     no GPU part never call take_lock and never stop or restore the server.
#   - one output dir per script under $QDH/gate/<name>/; all output is logged there (setup_out); DONE is written last.
#   - finish (EXIT trap) runs gpu_done if it has not run (a no-op when the lock was never taken), then writes DONE.
#   - engine arms take their env from $T/q4_extra_env.json (envjson writes it); STRATA_LEARN_PROFILE=0 always.
#   - offline Python jobs (offline_py) start when MemAvailable >= 3500 MB, waiting (polling every 30 s, up to
#     OFFLINE_WAIT_MAX s, default 3600) when memory is short; capped by systemd-run; one at a time (flock $T/offline.lock).
#   - learned files are never deleted (a file that would be replaced is moved aside, fresh_dir).
#
# LEARNED STATE (15 Dec, owner's rule, no exceptions).  No test engine writes into a served model's live folder:
#   learned_begin (after stop_server, before the first engine start) hashes the live paths into live_hashes_begin.txt,
#   copies each live learned folder to $OUT/learned_<role>/ and makes every test start use the copy:
#     35B (host)  : LIVE_35 -> $OUT/learned_host.   Its config comes from a gate variant file (variant35.json: the MTP
#                   serving variant with the live --expert-profile / --expert-profile-save replaced by the copy's paths),
#                   passed as Q4_VARIANT; Q4_PACK names the pack farm below.  make_qwen4_cfg.py runs before the start
#                   too (pre-check); after the start the generated $T/qwen4_cfg.json is checked again.
#     QFN (donor) : LIVE_QFN -> $OUT/learned_donor.  startqfn runs qfn_gate_cfg.py (this gate's config script, reached
#                   through QFN_CFG_SCRIPT): it runs the original make_qfn*_cfg.py unchanged, then moves every learned,
#                   pack and cache path to the copies.  Checked before and after the start.
#     Pack dirs   : the 22 GB and 1.4 GB pack folders are not copied: $OUT/pack_<role>/ is a farm of symlinks to the
#                   live pack's files; only online-tune.txt and prefill-chunk.txt (the files the engine writes there) are
#                   real copies.  The live small files are hashed too.
#     35B prompt  : make_qwen4_cfg.py fixes the cache path (/mnt/nvme/qwen4-pack/prompt-cache), so the gate backs it up
#                   in learned_begin and restores it after every arm (cache_restore, in stop_server and finish).
#   A start whose config still names a live path is refused (REFUSED ... no engine kept).
#   finish: cleanup_extra, stop_server if an arm is open, cache_restore, learned_before_serving (hash, before the
#   serving restore), restore_serving, learned_end (hash after; "LIVE LEARNED UNCHANGED" or "LIVE LEARNED CHANGED: ...").
#   learned_end is a no-op with a clear note when learned_begin did not run (the script stopped before any test).
#
# Models and their files (checked 14 Dec, see the gate scripts' headers):
#   host  = Qwen4 35B-A3B  (a):  GGUF dir /home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL
#                                pack    /mnt/nvme/qwen4-pack/ud-q4_k_xl (native_experts.txt, v3, 256 experts)
#                                profile /mnt/nvme/qwen4-pack/learned/profile-learned.bin (STRP)
#   donor = Qwen3.8 Flash-Next (b): GGUF dir /mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL
#                                pack    /mnt/nvme/strata-data/packs/q4kxl (native_experts.txt, v4, 512 experts)
#                                profile /mnt/nvme/strata-data/test-profile/expert-profile.bin (STRP)

T=/root/.claude/jobs/743230e4/tmp
QDH=/mnt/nvme/strata-data/qdh
STAGE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)   # the worktree these scripts live in
GATE=$STAGE/tools/qdh/gate
BIN_STAGE=$QDH/bin-stage                       # $BIN_STAGE/build-cuda/{strata,libstrata_kq.so,subfit_fit}
HOST_GGUF_DIR=/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL
DONOR_GGUF_DIR=/mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL
HOST_PACK=/mnt/nvme/qwen4-pack/ud-q4_k_xl
DONOR_PACK=/mnt/nvme/strata-data/packs/q4kxl
HOST_PROFILE=/mnt/nvme/qwen4-pack/learned/profile-learned.bin
DONOR_PROFILE=/mnt/nvme/strata-data/test-profile/expert-profile.bin
HOST_CACHE=/mnt/nvme/qwen4-pack/prompt-cache     # the 35B's served prompt cache (fixed in make_qwen4_cfg.py)
MAPS=$QDH/align1/maps
ROW2=$QDH/row2
SERVER_LOG=$T/lan_server.log
VENV_PY=/home/Projects/hotrod/Strata/.venv/bin/python     # numpy (align.py, row_ref.py)
GGUF_PY_DIR=/home/Projects/hotrod/Strata/third_party/llama.cpp/gguf-py

# the live roots (the served folders): learned folders, pack folders, prompt caches
LIVE_35=/mnt/nvme/qwen4-pack/learned
LIVE_QFN=/mnt/nvme/strata-data/test-profile
LIVE_PACK_35=/mnt/nvme/qwen4-pack/ud-q4_k_xl
LIVE_PACK_QFN=/mnt/nvme/strata-data/packs/q4kxl
LIVE_CACHE_35=/mnt/nvme/qwen4-pack/prompt-cache
LIVE_CACHE_QFN=/mnt/nvme/strata-data/prompt-cache-qfn-test
PACK_WRITTEN="online-tune.txt prefill-chunk.txt"   # the pack-dir files the engine writes (real copies in a pack farm)

LEARNED_BEGUN=0     # set by learned_begin
ARM_OPEN=0          # a test engine was started and not yet stopped
LOCK_HELD=0         # fd 9 holds the 8095 lock (take_lock .. gpu_done)
GPU_DONE=0          # gpu_done has run (or the script never took the lock)
OFFLINE_WAIT_MAX=${OFFLINE_WAIT_MAX:-3600}   # seconds offline_py waits for memory before it skips a job
CACHE_DIRTY=0       # the 35B's live prompt cache holds test entries (to be restored from CACHE_BK)
CACHE_BK=""         # the 35B's prompt-cache backup (learned_begin)
QFN_MAP_JSON='[]'   # the QFN config's live -> copy roots (learned_begin)

stamp() { echo "[$(date '+%F %T')] $*"; }

# setup_out NAME: the output dir, everything below is logged to $OUT/log.txt as well as stdout
setup_out() {
  OUT=$QDH/gate/$1
  mkdir -p "$OUT"
  exec > >(tee -a "$OUT/log.txt") 2>&1
  stamp "start $1 (pid $$)"
}

# take_lock: the 8095 lock (shared with the main session), at the start of the GPU part only; gpu_done releases it
take_lock() {
  exec 9> "$T/8095.lock"
  flock 9
  LOCK_HELD=1
  GPU_DONE=0
  stamp "8095 lock taken (GPU part)"
}

# gpu_done: the end of the GPU part, run once.  An open arm is stopped, the learned state is checked, serving is restored
# (the normal config), the learned verdict is written, and the lock is released (fd 9 closed).  A script that never took
# the lock has nothing to do here (it never touched the server).  finish calls this too when it has not run.
gpu_done() {
  [ "$GPU_DONE" = 1 ] && return 0
  GPU_DONE=1
  if declare -F cleanup_extra >/dev/null; then cleanup_extra; fi
  if [ "$LOCK_HELD" != 1 ]; then return 0; fi
  if [ "$ARM_OPEN" = 1 ]; then stop_server; fi
  learned_before_serving
  restore_serving
  learned_end
  exec 9>&-
  LOCK_HELD=0
  stamp "8095 lock released (GPU part done, serving restored)"
}

mem_avail_mb() { awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo; }

clear_dir() {   # clear_dir DIR: the contents of a gate-owned folder (a copy or a test cache) are emptied, the folder kept
  [ -d "$1" ] && find "$1" -mindepth 1 -delete 2>/dev/null
  stamp "cleared: $1"
}

# envjson K=V ...: writes the JSON object of the engine env to stdout (the file is written by the caller)
envjson() {
  python3 -I -c "import json,sys; print(json.dumps(dict(a.split('=', 1) for a in sys.argv[1:])))" "$@"
}

# offline_py NAME CMD...: one offline job, capped (2 GB anonymous via systemd-run); peak RSS from /usr/bin/time -v.
# Starts only when MemAvailable >= 3500 MB.  When memory is short it WAITS (polls every 30 s, up to OFFLINE_WAIT_MAX s,
# logging), then skips with a log line.  One job at a time across the gate scripts (flock on $T/offline.lock).
offline_py() {
  local name=$1; shift
  local avail waited=0
  avail=$(mem_avail_mb)
  while [ "${avail:-0}" -lt 3500 ]; do
    if [ "$waited" -ge "$OFFLINE_WAIT_MAX" ]; then
      stamp "SKIPPED $name: only ${avail} MB available (< 3500) after waiting ${waited} s"
      return 1
    fi
    [ "$waited" -eq 0 ] && stamp "WAIT $name: only ${avail:-0} MB available (< 3500); polling every 30 s, up to $OFFLINE_WAIT_MAX s"
    sleep 30
    waited=$((waited + 30))
    avail=$(mem_avail_mb)
  done
  [ "$waited" -gt 0 ] && stamp "$name: memory is back after ${waited} s"
  stamp "run $name (available ${avail} MB)"
  local t0 t1 rc
  t0=$(date '+%F %T')
  flock "$T/offline.lock" systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    /usr/bin/time -v -o "$OUT/time_$name.txt" "$@"
  rc=$?
  t1=$(date '+%F %T')
  stamp "end $name: exit $rc, start $t0, end $t1, $(grep -a 'Maximum resident' "$OUT/time_$name.txt" 2>/dev/null)"
  return $rc
}

# api_key: the server's key (lan_server.info, rewritten at each start: read it after READY). KEY is set by the start helpers.
api_key() {
  python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['api_key'])" "$T/lan_server.info"
}
# key_file: the key as record_pair.py reads it ({"api_key": ...}), in $T (not in the logs), mode 600
key_file() {
  python3 -I -c "import json,sys; json.dump({'api_key': sys.argv[1]}, open(sys.argv[2], 'w'))" "$KEY" "$T/gate_key.json"
  chmod 600 "$T/gate_key.json"
  echo "$T/gate_key.json"
}

# ---------------------------------------------------------------- learned state (see the header)
hash_tree() {   # hash_tree DIR: sha256 of every regular file below DIR ("MISSING DIR" when there is none)
  if [ -d "$1" ]; then find "$1" -type f -print0 | sort -z | xargs -0 -r sha256sum; else echo "MISSING $1"; fi
}
hash_one() {    # hash_one FILE
  if [ -f "$1" ]; then sha256sum "$1"; else echo "MISSING $1"; fi
}
live_hashes() { # live_hashes OUTFILE: every live path a test could write: the learned folders, the pack files the engine
                # writes, the 35B's prompt cache, the QFN test cache
  {
    hash_tree "$LIVE_35"
    hash_tree "$LIVE_QFN"
    hash_tree "$LIVE_CACHE_35"
    hash_tree "$LIVE_CACHE_QFN"
    for p in "$LIVE_PACK_35" "$LIVE_PACK_QFN"; do
      for f in $PACK_WRITTEN; do hash_one "$p/$f"; done
    done
  } > "$1"
}
fresh_dir() {   # fresh_dir DIR: DIR moved aside when it exists (never deleted), then made
  if [ -e "$1" ] || [ -L "$1" ]; then mv "$1" "$1.old.$(date +%s)"; stamp "moved aside: $1"; fi
  mkdir -p "$1"
}
learned_copy() {   # learned_copy LIVE DST: a copy of a live learned folder (its files, cp -a)
  fresh_dir "$2"
  cp -a "$1/." "$2/"
  stamp "copied $1 -> $2 ($(find "$2" -type f | wc -l) files)"
}
farm_make() {   # farm_make LIVE_PACK DST: a symlink farm of a live pack folder; the files the engine writes are real copies
  fresh_dir "$2"
  local name
  while IFS= read -r name; do
    if [[ " $PACK_WRITTEN " == *" $name "* ]]; then
      [ -f "$1/$name" ] && cp -p "$1/$name" "$2/$name"
    else
      ln -s "$1/$name" "$2/$name"
    fi
  done < <(find "$1" -mindepth 1 -maxdepth 1 -printf '%f\n')
  stamp "pack farm $2 -> $1 ($(find "$2" -mindepth 1 -maxdepth 1 | wc -l) entries; written files copied)"
}
cache_clear_35() {   # the live 35B prompt cache is emptied for an arm (its backup was taken in learned_begin)
  [ -d "$LIVE_CACHE_35" ] && find "$LIVE_CACHE_35" -mindepth 1 -delete 2>/dev/null
  CACHE_DIRTY=1
  stamp "prompt cache cleared for the arm (backup: $CACHE_BK)"
}
cache_restore() {   # the live 35B prompt cache is put back as learned_begin saw it (a no-op unless an arm dirtied it)
  if [ "$CACHE_DIRTY" = 1 ] && [ -n "$CACHE_BK" ] && [ -d "$CACHE_BK" ]; then
    find "$LIVE_CACHE_35" -mindepth 1 -delete 2>/dev/null
    cp -a "$CACHE_BK/." "$LIVE_CACHE_35/"
    CACHE_DIRTY=0
    stamp "prompt cache restored from its backup: $LIVE_CACHE_35 ($(find "$LIVE_CACHE_35" -type f | wc -l) files)"
  fi
}

# learned_begin: at the script's start, after stop_server and before the first engine start (idempotent)
learned_begin() {
  [ "$LEARNED_BEGUN" = 1 ] && return 0
  stamp "learned state: hashes and copies taken before the first engine start"
  live_hashes "$OUT/live_hashes_begin.txt"
  stamp "live hashes: $OUT/live_hashes_begin.txt ($(grep -c . "$OUT/live_hashes_begin.txt") lines)"
  learned_copy "$LIVE_35" "$OUT/learned_host"
  learned_copy "$LIVE_QFN" "$OUT/learned_donor"
  farm_make "$LIVE_PACK_35" "$OUT/pack_host"
  farm_make "$LIVE_PACK_QFN" "$OUT/pack_donor"
  fresh_dir "$OUT/cache_donor"
  fresh_dir "$OUT/cache_quant"
  CACHE_BK="$OUT/prompt_cache_host_backup"
  fresh_dir "$CACHE_BK"
  [ -d "$LIVE_CACHE_35" ] && cp -a "$LIVE_CACHE_35/." "$CACHE_BK/"
  stamp "prompt cache backup: $CACHE_BK ($(find "$CACHE_BK" -type f | wc -l) files)"
  python3 -I "$GATE/learned_guard.py" variant35 "$T/q4_variant_mtp.json" "$OUT/variant35.json" "$LIVE_35" "$OUT/learned_host" || return 1
  QFN_MAP_JSON=$(python3 -I -c "import json,sys; a=sys.argv[1:]; print(json.dumps([[a[0],a[1]],[a[2],a[3]],[a[4],a[5]]]))" \
    "$LIVE_QFN" "$OUT/learned_donor" "$LIVE_PACK_QFN" "$OUT/pack_donor" "$LIVE_CACHE_QFN" "$OUT/cache_donor")
  LEARNED_BEGUN=1
  stamp "learned state ready: tests use the copies (35B: $OUT/learned_host, QFN: $OUT/learned_donor)"
}

# learned_before_serving: in finish, after the arms and before restore_serving
learned_before_serving() {
  if [ "$LEARNED_BEGUN" != 1 ]; then stamp "LIVE LEARNED NOT CHECKED: learned_begin did not run (no test engine was started)"; return 0; fi
  cache_restore
  live_hashes "$OUT/live_hashes_before_serving.txt"
  local d
  d=$(python3 -I "$GATE/learned_guard.py" diff "$OUT/live_hashes_begin.txt" "$OUT/live_hashes_before_serving.txt")
  if [ "$d" = UNCHANGED ]; then
    stamp "live learned state before the serving restore: unchanged"
  else
    stamp "LIVE LEARNED CHANGED BEFORE THE SERVING RESTORE (the tests): $(echo "$d" | tr '\n' ';')"
  fi
}

# learned_end: in finish, after restore_serving: the verdict
learned_end() {
  if [ "$LEARNED_BEGUN" != 1 ]; then stamp "LIVE LEARNED NOT CHECKED: learned_begin did not run (no test engine was started)"; return 0; fi
  live_hashes "$OUT/live_hashes_end.txt"
  local d
  d=$(python3 -I "$GATE/learned_guard.py" diff "$OUT/live_hashes_begin.txt" "$OUT/live_hashes_end.txt")
  if [ "$d" = UNCHANGED ]; then
    stamp "LIVE LEARNED UNCHANGED (hashes: $OUT/live_hashes_begin.txt vs live_hashes_end.txt)"
  else
    stamp "LIVE LEARNED CHANGED: $(echo "$d" | tr '\n' ' ')"
  fi
}

# check35 / checkqfn NAME: the generated config names no live learned folder, pack or cache (35B: its cache is the backed-up one)
check35_file() {   # check35_file FILE NAME: a 35B config file (the generated one, or a derived one)
  python3 -I "$GATE/learned_guard.py" check "$1" "$2" --forbid "$LIVE_35" --forbid "$LIVE_PACK_35" \
    --forbid "$LIVE_QFN" --forbid "$LIVE_PACK_QFN" --forbid "$LIVE_CACHE_QFN" --cache-ok "$LIVE_CACHE_35"
}
check35() {
  check35_file "$T/qwen4_cfg.json" "$1"
}
checkqfn() {
  python3 -I "$GATE/learned_guard.py" check "$T/qfn_cfg.json" "$1" --forbid "$LIVE_35" --forbid "$LIVE_PACK_35" \
    --forbid "$LIVE_QFN" --forbid "$LIVE_PACK_QFN" --forbid "$LIVE_CACHE_35" --forbid "$LIVE_CACHE_QFN" --cache-ok "$OUT/cache_donor"
}

stop_server() {
  stamp "stop 8095"
  bash "$T/stop_8095.sh" 9>&- 2>&1          # 9>&-: the server never inherits the 8095 lock
  ARM_OPEN=0
  cache_restore
}

# start35 TREE TAG: the 35B on 8095 (serving config from make_qwen4_cfg.py with the MTP variant, paths in the copies).
# TREE "" = the serving binary.  $T/q4_extra_env.json must be written by the caller first.  Sets READY_OK=1 or 0; LOGN.
start35() {
  cd "$T" || return 1
  READY_OK=0
  if [ "$LEARNED_BEGUN" != 1 ]; then stamp "REFUSED arm $2: learned_begin has not run"; return 0; fi
  if [ -n "$1" ]; then export Q4TREE="$1"; else unset Q4TREE; fi
  cache_clear_35
  # pre-check: the config make_qwen4_cfg.py generates for this arm (the start script generates the same one)
  if ! Q4_VARIANT="$OUT/variant35.json" Q4_PACK="$OUT/pack_host" python3 -I make_qwen4_cfg.py > "$OUT/cfg_pre_$2.txt" 2>&1 \
     || ! check35 "$2 (before start)" > "$OUT/cfgcheck_pre_$2.txt" 2>&1; then
    cat "$OUT/cfgcheck_pre_$2.txt" 2>/dev/null; stamp "REFUSED arm $2 before the start: its config names a live path"
    unset Q4TREE; return 0
  fi
  cat "$OUT/cfgcheck_pre_$2.txt"
  LOGN=$(wc -l < "$SERVER_LOG" 2>/dev/null || echo 0)
  ARM_OPEN=1
  Q4_VARIANT="$OUT/variant35.json" Q4_PACK="$OUT/pack_host" Q4_NOFLAG=1 bash start_8095_q4model.sh 9>&- > "$OUT/start_$2.txt" 2>&1
  unset Q4TREE
  grep -a -E '^(READY|NOT READY)' "$OUT/start_$2.txt" | head -1
  if grep -q '^READY' "$OUT/start_$2.txt" && check35 "$2 (after start)" > "$OUT/cfgcheck_$2.txt" 2>&1; then
    cat "$OUT/cfgcheck_$2.txt"
    READY_OK=1; KEY=$(api_key)
  else
    cat "$OUT/cfgcheck_$2.txt" 2>/dev/null
    stamp "NOT READY or REFUSED: arm $2 skipped"
    stop_server
  fi
}

# startqfn TREE TAG ORIG: QFN on 8095 (start_8095_qfn.sh) with this gate's config script around ORIG
# (make_qfn_cfg.py or make_qfn_full_cfg.py, the original in $T).  TREE = the binary tree ("" = default Strata-q4).
startqfn() {
  cd "$T" || return 1
  READY_OK=0
  if [ "$LEARNED_BEGUN" != 1 ]; then stamp "REFUSED arm $2: learned_begin has not run"; return 0; fi
  if [ -n "$1" ]; then export QFN_TREE="$1"; else unset QFN_TREE; fi
  local rel
  rel=$(python3 -I -c "import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))" "$GATE/qfn_gate_cfg.py" "$T")
  export QFN_CFG_SCRIPT="$rel" QFN_GATE_ORIG="$3" QFN_GATE_MAP="$QFN_MAP_JSON" QFN_GATE_CACHE="$OUT/cache_donor"
  clear_dir "$OUT/cache_donor"
  # pre-check: the config the gate script writes for this arm (the start script writes the same one)
  if ! python3 -I "$T/$QFN_CFG_SCRIPT" > "$OUT/cfg_pre_$2.txt" 2>&1 || ! checkqfn "$2 (before start)" > "$OUT/cfgcheck_pre_$2.txt" 2>&1; then
    cat "$OUT/cfg_pre_$2.txt" "$OUT/cfgcheck_pre_$2.txt" 2>/dev/null
    stamp "REFUSED arm $2 before the start: its config names a live path"
    unset QFN_TREE QFN_CFG_SCRIPT QFN_GATE_ORIG QFN_GATE_MAP QFN_GATE_CACHE; return 0
  fi
  cat "$OUT/cfgcheck_pre_$2.txt"
  LOGN=$(wc -l < "$SERVER_LOG" 2>/dev/null || echo 0)
  ARM_OPEN=1
  bash start_8095_qfn.sh 9>&- > "$OUT/start_$2.txt" 2>&1
  unset QFN_TREE QFN_CFG_SCRIPT QFN_GATE_ORIG QFN_GATE_MAP QFN_GATE_CACHE
  grep -a -E '^(READY|NOT READY)' "$OUT/start_$2.txt" | head -1
  if grep -q '^READY' "$OUT/start_$2.txt" && checkqfn "$2 (after start)" > "$OUT/cfgcheck_$2.txt" 2>&1; then
    cat "$OUT/cfgcheck_$2.txt"
    READY_OK=1; KEY=$(api_key)
  else
    cat "$OUT/cfgcheck_$2.txt" 2>/dev/null
    stamp "NOT READY or REFUSED: arm $2 skipped"
    stop_server
  fi
}

# qdh_lines TAG: the engine's own qdh lines written since the start (LOGN), copied to $OUT/qdh_$TAG.txt
# returns 0 when a switch line is there ("decode row on layer" or "prompt row"), 1 otherwise (SWITCH NOT APPLIED)
switch_check() {
  tail -n +$((LOGN + 1)) "$SERVER_LOG" 2>/dev/null | grep -a 'strata qdh' > "$OUT/qdh_$1.txt"
  if grep -a -q -E 'strata qdh: (decode row on layer|prompt row)' "$OUT/qdh_$1.txt" && ! grep -a -q 'refused' "$OUT/qdh_$1.txt"; then
    stamp "switch applied ($1): $(grep -a -o -E 'strata qdh: (decode row on layer [0-9]+|prompt row)' "$OUT/qdh_$1.txt" | head -1)"
    return 0
  fi
  stamp "SWITCH NOT APPLIED ($1): no 'decode row on layer' / 'prompt row' line in $SERVER_LOG since the start"
  return 1
}

restore_serving() {
  stamp "restore normal serving"
  cd "$T" || return 0
  unset Q4TREE QFN_TREE QFN_CFG_SCRIPT QFN_GATE_ORIG QFN_GATE_MAP QFN_GATE_CACHE
  command cp -f q4_variant_mtp.json q4_variant.json
  echo '{}' > q4_extra_env.json
  Q4_NOFLAG=1 bash start_8095_q4model.sh 9>&- > "$OUT/restore_serving.txt" 2>&1
  grep -a -E '^(READY|NOT READY)' "$OUT/restore_serving.txt" | head -1
  curl -s -m 20 localhost:8095/health; echo
}

# finish: EXIT trap.  gpu_done runs here when the script did not reach it (an early exit inside the GPU part restores serving;
# a script with no lock does nothing to the server).  Then DONE is written.
finish() {
  local rc=$?
  gpu_done
  stamp "end (exit $rc)"
  echo DONE > "$OUT/DONE"
}
