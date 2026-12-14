#!/bin/bash
# QDH gate, subfit real-data test: the stand-in sample logger (SPEC-substitute-fit stage 1a) on both models, then
# tools/subfit_fit (shape-agnostic) on each model's samples.  Proves the fit runs on two shapes: the 35B (n_embd 2048,
# 256 experts) and QFN (n_embd 2560, 512 experts).
#
#   arm host   (35B): the default serving binary and config (start35 ""), the sample switches on, NREQ short panel prompts
#                     (max_tokens MAXTOK, temperature 0 via research_run, the API key), then the server stopped.
#   arm donor  (QFN): the same switches and the same prompts (startqfn "" make_qfn_full_cfg.py).
#   offline    (8095 stopped, offline_py): subfit_fit --dump 5, then subfit_fit --samples --gguf --pack --profile
#              --max-samples 2000, for each model (no GPU; it runs on the CPU).
#   then serving is restored (finish).  Output: /mnt/nvme/strata-data/qdh/gate/subfit/ (log.txt, requests, samples/).
#
# WHERE THE SAMPLE FILE GOES (verified by reading src/program/generate.cpp, src/core/verify.cpp):
#   The engine has no path switch of its own.  It writes subfit-samples-<model fingerprint>.bin into the folder of the
#   expert profile it reads (--expert-profile, else --expert-profile-save; standin_tune_path / subfit_set_path).  The serving
#   configs read their profiles from the learned folders: the 35B from /mnt/nvme/qwen4-pack/learned/ (profile-empty.bin),
#   QFN from /mnt/nvme/strata-data/test-profile/.  So the file lands in those learned folders.  This script does not
#   change the serving configs (a path change would also change the profile the engine reads).  Instead, learned state is
#   protected like this:
#     - before each arm, every file of the learned folder is copied to $OUT/snap/<arm>/ (cp -p);
#     - after each arm (server stopped), every file the arm CREATED (the sample file, and any new learned file) is MOVED
#       to $OUT/new/<arm>/ (moved, never deleted); every file the arm CHANGED gets its snapshot copy back (cmp-checked);
#     - the sample file is then moved on to $OUT/samples/<arm>.bin for the fit;
#     - cleanup_extra (the EXIT trap, before serving is restored) does the same restore again, so an aborted run also
#       leaves the learned folders as they were.  The log prints "differ 0" when the restore checked clean.
#   If a sample file of that name ever existed before, the engine would append to it: the snapshot put it back at the
#   end, and the fit reads the new file only (the one moved out of the folder during the arm).
#
# SWITCHES (on top of the serving config; STRATA_LEARN_PROFILE=0 always):
#   STRATA_SUBFIT_LOG=1          the logger (tags 1 and 2).
#   STRATA_FRAGILE_RECHECK=1     needed for tag 2 on ordinary requests: verify.cpp lrn_on requires route_resident_cfg().fragile_on
#                                (the serving config has it 0).  Docs W8 / SPEC-substitute-fit say probes need no re-check; the
#                                code says they do.  Tag 1 needs the re-check's cut windows as well.
#   STRATA_SUBFIT_APPLY=off      no stand-in correction is applied (serving config: flip, which is inert with the re-check off).
#   STRATA_SUBFIT_PROBE_EVERY=4  a probe window per 4 decode windows (default 64 gives too few records for 8 requests).
# The re-check makes decode slower (docs: ~20-27%), so this arm is not a speed measurement.
#
# Downtime on 8095: from the stop at the start to the restore at the end: two engine starts with the sample switches
# (the 35B load is up to ~15 min, QFN less), 8 requests of up to MAXTOK tokens (a few minutes), one restore start (the
# 35B again, up to ~15 min), and the offline fits. Expected: about 45-60 min.
# Known risk, not checked by reading: the donor pack (/mnt/nvme/strata-data/packs/q4kxl) has NO experts.bin; its
# native_experts.txt names GGUF shards that are not in the pack folder.  subfit_fit --pack on it may fail to open the
# experts; the fit for donor is run anyway and its result is the answer.

HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/common.sh"

BIN_SUBFIT=$BIN_STAGE/build-cuda/subfit_fit
LEARN_HOST=$(dirname "$HOST_PROFILE")      # /mnt/nvme/qwen4-pack/learned (the 35B's --expert-profile folder)
LEARN_DONOR=$(dirname "$DONOR_PROFILE")    # /mnt/nvme/strata-data/test-profile (QFN's --expert-profile folder)
HOST_GGDIR=$HOST_GGUF_DIR
DONOR_GGDIR=$DONOR_GGUF_DIR
NREQ=${NREQ:-8}
MAXTOK=${MAXTOK:-800}
PROBE_EVERY=${PROBE_EVERY:-4}
SUB_ENV=(STRATA_LEARN_PROFILE=0 STRATA_SUBFIT_LOG=1 STRATA_FRAGILE_RECHECK=1 STRATA_SUBFIT_APPLY=off
         STRATA_SUBFIT_PROBE_EVERY="$PROBE_EVERY")

# ---------------------------------------------------------------- functions (all defined before the trap can fire)
panel_slice() {   # $OUT/slice.jsonl: the NREQ shortest panel prompts (by characters, then id)
  "$VENV_PY" -I - "$STAGE/data/qdh_panel/panel.jsonl" "$OUT/slice.jsonl" "$NREQ" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
rows.sort(key=lambda r: (len(r["prompt"]), r["id"]))
pick = rows[: int(sys.argv[3])]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for r in pick:
        f.write(json.dumps(r) + "\n")
print("slice:", len(pick), "items:", " ".join(r["id"] for r in pick))
PY
}

snap_learned() {   # snap_learned ARM DIR: a copy of every file of DIR in $OUT/snap/ARM (taken before the arm starts)
  local d=$OUT/snap/$1 f list
  mkdir -p "$d"
  list=$(find "$2" -mindepth 1 -maxdepth 1 -type f -printf '%f\n') || return 1
  while IFS= read -r f; do
    [ -n "$f" ] && { cp -p "$2/$f" "$d/$f" || return 1; }
  done <<< "$list"
  stamp "snapshot $1: $(find "$d" -mindepth 1 -maxdepth 1 -type f | wc -l) files of $2"
}

restore_learned() {   # restore_learned ARM DIR: DIR as snap_learned saw it (created files moved out, changed files copied back)
  local d=$OUT/snap/$1 f list n_new=0 n_diff=0
  [ -d "$d" ] || return 0
  mkdir -p "$OUT/new/$1"
  list=$(find "$2" -mindepth 1 -maxdepth 1 -type f -printf '%f\n')
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    if [ ! -e "$d/$f" ]; then mv -n "$2/$f" "$OUT/new/$1/$f"; n_new=$((n_new + 1)); fi
  done <<< "$list"
  list=$(find "$d" -mindepth 1 -maxdepth 1 -type f -printf '%f\n')
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    cmp -s "$d/$f" "$2/$f" || cp -p "$d/$f" "$2/$f"
  done <<< "$list"
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    cmp -s "$d/$f" "$2/$f" || n_diff=$((n_diff + 1))
  done <<< "$list"
  stamp "restored $1 ($2): $n_new created file(s) moved to $OUT/new/$1, differ $n_diff"
}

collect_samples() {   # collect_samples ARM: the arm's sample file, moved from $OUT/new/ARM to $OUT/samples/ARM.bin
  local s n
  mkdir -p "$OUT/samples"
  n=$(find "$OUT/new/$1" -maxdepth 1 -name 'subfit-samples-*.bin' 2>/dev/null | wc -l)
  if [ -e "$OUT/samples/$1.bin" ]; then stamp "samples $1: $OUT/samples/$1.bin already there (not replaced)"; return 0; fi
  if [ "$n" -ge 1 ]; then
    s=$(find "$OUT/new/$1" -maxdepth 1 -name 'subfit-samples-*.bin' | head -1)
    mv "$s" "$OUT/samples/$1.bin"
    stamp "samples $1: $(basename "$s") -> $OUT/samples/$1.bin ($(stat -c %s "$OUT/samples/$1.bin") bytes; $n sample file(s) in the arm)"
  else
    stamp "NO SAMPLE FILE for $1: nothing written to the learned folder"
  fi
}

requests() {   # requests ARM: NREQ answers on the server (research_run: temperature 0, max_tokens MAXTOK, the API key)
  "$VENV_PY" -I "$STAGE/tools/research_run.py" --url http://127.0.0.1:8095 --api-key "$KEY" \
    --questions "$OUT/slice.jsonl" --max-tokens "$MAXTOK" --split all --json "$OUT/answers_$1.json" > "$OUT/requests_$1.log" 2>&1
  stamp "requests $1 exit $?"
}

subfit_lines() {   # subfit_lines ARM: the engine's subfit lines since the start (LOGN) -> $OUT/subfit_ARM.txt; 0 when the file was opened
  tail -n +$((LOGN + 1)) "$SERVER_LOG" 2>/dev/null | grep -a -E 'strata subfit|subfit log' > "$OUT/subfit_$1.txt"
  if grep -a -q 'strata subfit: samples to' "$OUT/subfit_$1.txt"; then
    stamp "sample file opened ($1): $(grep -a -c 'subfit log' "$OUT/subfit_$1.txt") request-end line(s)"
    return 0
  fi
  stamp "SAMPLES NOT WRITTEN ($1): no 'strata subfit: samples to' line since the start"
  return 1
}

cleanup_extra() {   # the EXIT trap, before serving is restored: server stopped, both learned folders put back
  stop_server
  restore_learned host "$LEARN_HOST"
  collect_samples host
  restore_learned donor "$LEARN_DONOR"
  collect_samples donor
}

# ---------------------------------------------------------------- preflight (before the lock: a failure here leaves serving alone)
[ -x "$BIN_SUBFIT" ] || { echo "no subfit_fit binary at $BIN_SUBFIT: build it first"; exit 1; }
[ -x "$VENV_PY" ] || { echo "no venv python at $VENV_PY"; exit 1; }
[ -f "$STAGE/tools/research_run.py" ] || { echo "no research_run.py in $STAGE/tools"; exit 1; }
[ -f "$STAGE/data/qdh_panel/panel.jsonl" ] || { echo "no panel at $STAGE/data/qdh_panel/panel.jsonl"; exit 1; }
[ -f "$HOST_PACK/experts.bin" ] || echo "note: $HOST_PACK has no experts.bin (native shards read in place)"
[ -f "$DONOR_PACK/experts.bin" ] || echo "note: $DONOR_PACK has NO experts.bin (native shards named in native_experts.txt): the donor fit may fail to open it"

take_lock
setup_out subfit
trap finish EXIT

stop_server
panel_slice

# ---------------------------------------------------------------- arm host (35B)
stamp "arm host (35B): default serving binary, sample switches on: ${SUB_ENV[*]}"
envjson "${SUB_ENV[@]}" > "$T/q4_extra_env.json"
snap_learned host "$LEARN_HOST"
start35 "" host
if [ "$READY_OK" = 1 ]; then
  requests host
  subfit_lines host
fi
stop_server
restore_learned host "$LEARN_HOST"
collect_samples host

# ---------------------------------------------------------------- arm donor (QFN)
stamp "arm donor (QFN): default serving binary, sample switches on"
envjson "${SUB_ENV[@]}" > "$T/q4_extra_env.json"
snap_learned donor "$LEARN_DONOR"
startqfn "" donor make_qfn_full_cfg.py
if [ "$READY_OK" = 1 ]; then
  requests donor
  subfit_lines donor
fi
stop_server
restore_learned donor "$LEARN_DONOR"
collect_samples donor

# ---------------------------------------------------------------- offline, 8095 stopped
for arm in host donor; do
  if [ "$arm" = host ]; then
    GG=$(ls "$HOST_GGDIR"/*-00001-of-*.gguf 2>/dev/null | head -1); PK=$HOST_PACK; PR=$HOST_PROFILE
  else
    GG=$(ls "$DONOR_GGDIR"/*-00001-of-*.gguf 2>/dev/null | head -1); PK=$DONOR_PACK; PR=$DONOR_PROFILE
  fi
  S=$OUT/samples/$arm.bin
  if [ ! -f "$S" ] || [ -z "$GG" ]; then stamp "no fit for $arm (samples: $([ -f "$S" ] && echo yes || echo no), gguf: ${GG:-none})"; continue; fi
  offline_py dump_$arm "$BIN_SUBFIT" --samples "$S" --dump 5
  offline_py fit_$arm "$BIN_SUBFIT" --samples "$S" --gguf "$GG" --pack "$PK" --profile "$PR" --max-samples 2000
done
stamp "subfit gate done"
# restore: finish (trap): cleanup_extra, then serving
