#!/bin/bash
# QDH gate, subfit cross-check: tools/subfit_fit on the samples that subfit.sh wrote, with --crosscheck (the record's x, y_s
# and y_e recomputed from the native shards) and with --native (the native shard opened in place, no experts.bin needed).
# Offline only: 8095 is stopped for the whole run and restored at the end (finish, the EXIT trap).  No GPU, no engine.
# LEARNED STATE (15 Dec): no engine starts here; subfit_fit only reads the live profile folder.  learned_begin hashes the
# live learned folders before the run and learned_end (the verdict line) after it.
#
#   step 0  run-time check: subfit_fit with no arguments; its usage text must name --crosscheck and --native, else the
#           binary is not rebuilt and the script exits (the trap restores serving).
#   step 1  host (35B):  samples/host.bin, --crosscheck, --max-samples 4000
#   step 2  donor (QFN): samples/donor.bin, --crosscheck, --max-samples 4000, then the same without --crosscheck, 2000
#   step 3  host (35B):  samples/host.bin, without --crosscheck, --max-samples 2000
#
# Samples come from $QDH/gate/subfit/samples/ (subfit.sh). The GGUF is the first shard of each model (it holds the
# metadata); --native is the same shard. Each step's output goes to $OUT/<step>.txt and to the log ($OUT/log.txt).
# Output dir: $QDH/gate/subfit_cross/.

HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/common.sh"

BIN_SUBFIT=$BIN_STAGE/build-cuda/subfit_fit
SAMPLES=$QDH/gate/subfit/samples
HOST_SAMPLES=$SAMPLES/host.bin
DONOR_SAMPLES=$SAMPLES/donor.bin

# ---------------------------------------------------------------- functions (all defined before the trap can fire)
step() {   # step NAME CMD...: one offline job (offline_py: memory gate, capped run); its output to $OUT/NAME.txt and the log
  local name=$1 rc
  shift
  offline_py "$name" "$@" 2>&1 | tee -a "$OUT/$name.txt"
  rc=${PIPESTATUS[0]}
  stamp "step $name exit $rc (output $OUT/$name.txt)"
  return "$rc"
}

first_shard() {   # first_shard DIR: the first shard of a split GGUF (the one with the metadata)
  ls "$1"/*-00001-of-*.gguf 2>/dev/null | head -1
}

# ---------------------------------------------------------------- lock, output, serving (the trap restores serving on any exit)
take_lock
setup_out subfit_cross
trap finish EXIT

stop_server
learned_begin

# ---------------------------------------------------------------- step 0: the binary must be rebuilt (--crosscheck, --native)
[ -x "$BIN_SUBFIT" ] || { stamp "binary not rebuilt: no executable $BIN_SUBFIT"; exit 1; }
"$BIN_SUBFIT" > "$OUT/usage.txt" 2>&1
if ! grep -q -e '--crosscheck' "$OUT/usage.txt" || ! grep -q -e '--native' "$OUT/usage.txt"; then
  stamp "binary not rebuilt: $BIN_SUBFIT usage lacks --crosscheck or --native (see $OUT/usage.txt)"
  exit 1
fi
stamp "binary ok: $BIN_SUBFIT names --crosscheck and --native"

HOST_GG=$(first_shard "$HOST_GGUF_DIR")
DONOR_GG=$(first_shard "$DONOR_GGUF_DIR")
[ -f "$HOST_SAMPLES" ] || { stamp "no host samples at $HOST_SAMPLES"; exit 1; }
[ -f "$DONOR_SAMPLES" ] || { stamp "no donor samples at $DONOR_SAMPLES"; exit 1; }
[ -n "$HOST_GG" ] || { stamp "no first 35B shard in $HOST_GGUF_DIR"; exit 1; }
[ -n "$DONOR_GG" ] || { stamp "no first QFN shard in $DONOR_GGUF_DIR"; exit 1; }
stamp "host: samples $HOST_SAMPLES, gguf $HOST_GG, pack $HOST_PACK, profile $HOST_PROFILE"
stamp "donor: samples $DONOR_SAMPLES, gguf $DONOR_GG, pack $DONOR_PACK, profile $DONOR_PROFILE"
[ -f "$DONOR_PACK/experts.bin" ] || stamp "note: $DONOR_PACK has NO experts.bin: --native reads the shards named in native_experts.txt"

# ---------------------------------------------------------------- step 1: host (35B), with the cross-check
step host_cross "$BIN_SUBFIT" --samples "$HOST_SAMPLES" --gguf "$HOST_GG" --pack "$HOST_PACK" --native "$HOST_GG" \
  --profile "$HOST_PROFILE" --crosscheck --max-samples 4000

# ---------------------------------------------------------------- step 2: donor (QFN), with and without the cross-check
step donor_cross "$BIN_SUBFIT" --samples "$DONOR_SAMPLES" --gguf "$DONOR_GG" --pack "$DONOR_PACK" --native "$DONOR_GG" \
  --profile "$DONOR_PROFILE" --crosscheck --max-samples 4000
step donor_fit "$BIN_SUBFIT" --samples "$DONOR_SAMPLES" --gguf "$DONOR_GG" --pack "$DONOR_PACK" --native "$DONOR_GG" \
  --profile "$DONOR_PROFILE" --max-samples 2000

# ---------------------------------------------------------------- step 3: host (35B), without the cross-check
step host_fit "$BIN_SUBFIT" --samples "$HOST_SAMPLES" --gguf "$HOST_GG" --pack "$HOST_PACK" --native "$HOST_GG" \
  --profile "$HOST_PROFILE" --max-samples 2000

stamp "subfit cross-check done"
# restore: finish (trap): serving is restored, then DONE is written
