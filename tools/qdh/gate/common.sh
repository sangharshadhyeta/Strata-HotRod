#!/bin/bash
# Shared helpers for the QDH gate scripts (tools/qdh/gate/). SOURCED, never run on its own.
#
# Rules every gate script follows (the owner's, 14 Dec):
#   - 8095 lock: a script that stops, starts, builds or tests on 8095 holds $T/8095.lock for its whole run (take_lock).
#   - one output dir per script under $QDH/gate/<name>/; all output is logged there (setup_out); DONE is written last.
#   - the server is restored at the end whatever happened (finish, a trap on EXIT): the normal serving config
#     (q4_variant_mtp.json, empty extra env, start_8095_q4model.sh with the default binary).
#   - engine arms take their env from $T/q4_extra_env.json (envjson writes it); STRATA_LEARN_PROFILE=0 always.
#   - offline Python jobs run only if MemAvailable >= 6000 MB (offline_py), capped by systemd-run, one at a time.
#   - learned files are never deleted; prompt caches are cleared before each arm (clear_cache).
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
BIN_STAGE=$QDH/bin-stage                       # $BIN_STAGE/build-cuda/{strata,libstrata_kq.so,subfit_fit}
HOST_GGUF_DIR=/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL
DONOR_GGUF_DIR=/mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL
HOST_PACK=/mnt/nvme/qwen4-pack/ud-q4_k_xl
DONOR_PACK=/mnt/nvme/strata-data/packs/q4kxl
HOST_PROFILE=/mnt/nvme/qwen4-pack/learned/profile-learned.bin
DONOR_PROFILE=/mnt/nvme/strata-data/test-profile/expert-profile.bin
HOST_CACHE=/mnt/nvme/qwen4-pack/prompt-cache
MAPS=$QDH/align1/maps
ROW2=$QDH/row2
SERVER_LOG=$T/lan_server.log
VENV_PY=/home/Projects/Strata/.venv/bin/python     # numpy (align.py, row_ref.py)
GGUF_PY_DIR=/home/Projects/Strata/third_party/llama.cpp/gguf-py

stamp() { echo "[$(date '+%F %T')] $*"; }

# setup_out NAME: the output dir, everything below is logged to $OUT/log.txt as well as stdout
setup_out() {
  OUT=$QDH/gate/$1
  mkdir -p "$OUT"
  exec > >(tee -a "$OUT/log.txt") 2>&1
  stamp "start $1 (pid $$)"
}

# take_lock: the 8095 lock (shared with the main session), held until the script exits
take_lock() {
  exec 9> "$T/8095.lock"
  flock 9
  stamp "8095 lock taken"
}

clear_cache() {   # clear_cache DIR: a prompt cache is emptied, the directory kept
  [ -d "$1" ] && find "$1" -mindepth 1 -delete 2>/dev/null
  stamp "prompt cache cleared: $1"
}

qfn_cache_dir() {   # the QFN prompt cache path as the generated qfn_cfg.json holds it
  python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['prompt_cache_path'])" "$T/qfn_cfg.json" 2>/dev/null \
    || echo /mnt/nvme/strata-data/prompt-cache-qfn-test
}

# envjson K=V ...: writes the JSON object of the engine env to stdout (the file is written by the caller)
envjson() {
  python3 -I -c "import json,sys; print(json.dumps(dict(a.split('=', 1) for a in sys.argv[1:])))" "$@"
}

# offline_py NAME CMD...: one offline job, only when MemAvailable >= 6000 MB; peak RSS from /usr/bin/time -v
offline_py() {
  local name=$1; shift
  local avail
  avail=$(free -m | awk '/^Mem:/{print $7}')
  if [ "${avail:-0}" -lt 6000 ]; then
    stamp "SKIPPED $name: only ${avail} MB available (< 6000)"
    return 1
  fi
  stamp "run $name (available ${avail} MB)"
  local t0 t1 rc
  t0=$(date '+%F %T')
  systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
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

stop_server() {
  stamp "stop 8095"
  bash "$T/stop_8095.sh" 2>&1
}

# start35 TREE TAG: the 35B on 8095 (serving config from make_qwen4_cfg.py with the MTP variant). TREE "" = the serving binary.
# $T/q4_extra_env.json must be written by the caller first. Sets READY_OK=1 or 0; the switch log position LOGN.
start35() {
  cd "$T" || return 1
  command cp -f q4_variant_mtp.json q4_variant.json
  clear_cache "$HOST_CACHE"
  if [ -n "$1" ]; then export Q4TREE="$1"; else unset Q4TREE; fi
  LOGN=$(wc -l < "$SERVER_LOG" 2>/dev/null || echo 0)
  Q4_NOFLAG=1 bash start_8095_q4model.sh > "$OUT/start_$2.txt" 2>&1
  unset Q4TREE
  grep -a -E '^(READY|NOT READY)' "$OUT/start_$2.txt" | head -1
  if grep -q '^READY' "$OUT/start_$2.txt"; then READY_OK=1; KEY=$(api_key); else READY_OK=0; stamp "NOT READY: arm $2 skipped"; fi
}

# startqfn TREE TAG CFGSCRIPT: QFN on 8095 (start_8095_qfn.sh). TREE = the binary tree ("" = default Strata-q4).
startqfn() {
  cd "$T" || return 1
  clear_cache "$(qfn_cache_dir)"
  if [ -n "$1" ]; then export QFN_TREE="$1"; else unset QFN_TREE; fi
  export QFN_CFG_SCRIPT="$3"
  LOGN=$(wc -l < "$SERVER_LOG" 2>/dev/null || echo 0)
  bash start_8095_qfn.sh > "$OUT/start_$2.txt" 2>&1
  unset QFN_TREE QFN_CFG_SCRIPT
  grep -a -E '^(READY|NOT READY)' "$OUT/start_$2.txt" | head -1
  if grep -q '^READY' "$OUT/start_$2.txt"; then READY_OK=1; KEY=$(api_key); else READY_OK=0; stamp "NOT READY: arm $2 skipped"; fi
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
  unset Q4TREE QFN_TREE QFN_CFG_SCRIPT
  command cp -f q4_variant_mtp.json q4_variant.json
  echo '{}' > q4_extra_env.json
  Q4_NOFLAG=1 bash start_8095_q4model.sh > "$OUT/restore_serving.txt" 2>&1
  grep -a -E '^(READY|NOT READY)' "$OUT/restore_serving.txt" | head -1
  curl -s -m 20 localhost:8095/health; echo
}

# finish: EXIT trap. cleanup_extra (set by the script, optional) runs first, then serving is restored, then DONE is written.
finish() {
  local rc=$?
  if declare -F cleanup_extra >/dev/null; then cleanup_extra; fi
  restore_serving
  stamp "end (exit $rc)"
  echo DONE > "$OUT/DONE"
}
