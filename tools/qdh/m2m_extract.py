"""One layer's routed output on the loop recordings: 'host L' (Qwen, recorded picks) or 'donor M' (DeepSeek top-6).  Same rows
(stride 2) and same expert code as the one-to-one return maps (tools/qdh/expert_probe.py)."""
import sys, numpy as np
sys.path.insert(0, '/home/Projects/hotrod/Strata-living-model/tools/qdh')
import align, expert_probe as ep
side, layer = sys.argv[1], int(sys.argv[2])
D = '/mnt/nvme/qdh_hetero'
recA = align.read_rtr2(D + '/host_trace_loop_re.rtr2', 2048)
recB = align.read_rtr2(D + '/ds_trace_loop_qwen.rtr2', 5120)
_, idxA, idxB, common = align.pair_recordings(recA, recB)
sub = np.arange(0, len(common), 2)
gguf = ('/mnt/nvme/strata-data/models/qwen4-35b-a3b-heretic-v3-gsq-rco/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-*.gguf'
        if side == 'host' else '/mnt/nvme/models/deepseek41-flash-1214/IQ2_XXS-Engram-Q3_K/*.gguf')
H = 2048 if side == 'host' else 5120
rec, idx = (recA, idxA[layer][sub]) if side == 'host' else (recB, idxB[layer][sub])
tens = ep.lt.tensor_table(gguf)
deq = ep.lt.make_deq(tens)
gate = ep.gate_of(align.model_info(gguf))
Wr = ep.router_of(deq, layer, H)
names = [k for k in tens if k.startswith('blk.%d.exp_probs_b' % layer)]
bias = np.asarray(deq(names[0]), np.float32).reshape(-1) if names else None
out = np.lib.format.open_memmap('cache/%s_%02d.tmp' % (side, layer), mode='w+', dtype=np.float32, shape=(len(sub), H))
for s in range(0, len(sub), align.CHUNK):
    e = min(s + align.CHUNK, len(sub))
    X = align.bf16_to_f32(align.gather(rec, layer, idx[s:e], 'x'))
    if side == 'host':
        ids = align.gather(rec, layer, idx[s:e], 'ids').astype(np.int64)
        out[s:e] = ep.routed_out(deq, layer, X, ids, Wr, gate)
    else:
        out[s:e] = ep.routed_out(deq, layer, X, None, Wr, gate, n=6, bias=bias)
out.flush()
import os
os.rename('cache/%s_%02d.tmp' % (side, layer), 'cache/%s_%02d.npy' % (side, layer))
np.save('cache/keys.npy', common[sub] // align.KEY)
