#!/bin/bash
# Step 25's donor timing: the donor engine (strata-dsv41, DeepSeek 40 layers) reads the replay's longest conversation
# (the hand-off cut) and then follows 256 tokens, twice: with all layers (0-39) and stopped at layer 27
# (STRATA_DONOR_STOP_LAYER).  8095 down: the donor needs the whole 12 GiB card.
set -x
W=/mnt/nvme/qdh_hetero/val23
BIN=/home/Projects/hotrod/Strata-living-model/build/strata-dsv41
ARGS="--pack /mnt/nvme/strata-data/packs/ds1214 --max-context 131072 --eos 1 --vision off --reserve-mib 700 --vram-experts 0.5"
export STRATA_ROUTE_WMAX=0.2 DS4_RING=0 DS4_LEND=0 DS4_DENSE_RING=5
/usr/bin/python3 /mnt/nvme/qdh_hetero/step25_tokens.py || exit 1
for cfg in all stop27; do
    if [ "$cfg" = all ]; then unset STRATA_DONOR_STOP_LAYER; else export STRATA_DONOR_STOP_LAYER=27; fi
    echo "=== config $cfg (STRATA_DONOR_STOP_LAYER=${STRATA_DONOR_STOP_LAYER:-unset})"
    timeout 8m $BIN $ARGS --ids @$W/step25_cut_ids.txt --n 256 > $W/step25_$cfg.log 2>&1
    echo "rc=$?"
    grep -E "prompt:|decode per token|Engram per token" $W/step25_$cfg.log
done
echo STEP25_TIMING_DONE