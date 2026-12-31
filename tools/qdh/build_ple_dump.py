#!/usr/bin/env python3
"""Baby step 37: the per-position Qwen table values for the engine's single-pass row (the ple_file the spec points at).

The replay stream's tokens (segs_rework.json's loop_all, the 15 looping conversations joined) -> state_prep.py's
table_rows with ONE document (the short-read harness feeds the whole stream as one segment, so the engine's PLE sees one
doc and cuts only at EOS tokens, as table_rows does).  Output: raw [n_pos][2048] float32, indexed by the stream's position.
"""
import sys, os, json, numpy as np
sys.path[:0] = ['/home/Projects/hotrod/Strata-living-model/tools/qdh', '/root/.claude/jobs/743230e4/tmp/engram']
import row_ref
g = row_ref.gguf_mod()
src = open('/root/.claude/jobs/743230e4/tmp/engram/state_prep.py').read()
exec(src[src.index('def table_rows('):src.index('ple=table_rows(qids,doc)')])
segs = json.load(open(sys.argv[1] if len(sys.argv) > 1 else '/mnt/nvme/qdh_hetero/val27b/segs_rework.json'))
out = sys.argv[2] if len(sys.argv) > 2 else '/mnt/nvme/qdh_hetero/step37/ple_loopall.bin'
ids = np.array(segs[0]['ids'], np.int32)
n = len(ids)
print('stream tokens', n, 'EOS (248044) present:', int((ids == 248044).sum()))
ple = table_rows(ids, np.zeros(n, np.int32)).astype(np.float32)   # one document: no doc cuts
assert ple.shape == (n, 2048), ple.shape
with open(out, 'wb') as f:
    f.write(ple.tobytes())
print('wrote', out, os.path.getsize(out) // (1 << 20), 'MiB; std %.3f' % ple.std())