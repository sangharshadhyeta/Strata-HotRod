#!/usr/bin/env python3
"""Step 25's timing inputs: the replay2.jsonl conversations tokenised with the donor's own tokenizer.
The cut = the longest conversation (what the donor reads at a hand-off: the recent conversation plus the earlier call);
the stream prompt = a short one (the donor follows each token).  Writes the ids to files for --ids @file."""
import json
import sys
from tokenizers import Tokenizer, models

TD = "/mnt/nvme/strata-data/packs/ds1214/tokenizer"
vocab = json.load(open(TD + "/vocab.json"))
merges = []
with open(TD + "/merges.txt") as f:
    for line in f:
        if line.startswith("#"):
            continue
        a, b = line.split()
        merges.append((a, b))
tok = Tokenizer(models.BPE(vocab, merges))

convs = []
with open("/mnt/nvme/qdh_hetero/replay2.jsonl") as f:
    for line in f:
        line = line.strip()
        if line:
            convs.append(json.loads(line))

def text_of(c):
    parts = []
    for m in c["messages"]:
        parts.append("%s: %s" % (m["role"], m["content"]))
    return "\n".join(parts) + "\nassistant:"

longest = max(convs, key=lambda c: len(text_of(c)))
cut_ids = tok.encode(text_of(longest)).ids
short_ids = tok.encode("Say hi.").ids
print("conversations: %d, the longest (rp %s): %d tokens; the short: %d tokens"
      % (len(convs), longest["id"], len(cut_ids), len(short_ids)), file=sys.stderr)
open("/mnt/nvme/qdh_hetero/val23/step25_cut_ids.txt", "w").write(",".join(map(str, cut_ids)))
open("/mnt/nvme/qdh_hetero/val23/step25_short_ids.txt", "w").write(",".join(map(str, short_ids)))