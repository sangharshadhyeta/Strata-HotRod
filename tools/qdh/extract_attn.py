#!/usr/bin/env python3
"""Baby step 37: the donor's attention weights for the single-pass row, one .bin per donor layer.

Layout (tools read it back in src/qdh/row_decode.cpp): u32 magic 'SATN', u32 version 1, i32 donor layer, then the fp16
blobs q_a [5120][1280], q_b [1280][32768], kv [5120][512], wo_a [4096][8192], wo_b [8192][5120], then the fp32 attn_norm
[5120], q_a_norm [1280], kv_a_norm [512], sinks [64].  The weights are dequantised from the donor's GGUF shards with
row_ref's convention (the same step35_check.py uses).
"""
import sys, os, glob, struct, numpy as np
sys.path[:0] = ['/home/Projects/hotrod/Strata-living-model/tools/qdh']
import row_ref
g = row_ref.gguf_mod()
SH = '/mnt/nvme/models/deepseek41-flash-1214/IQ2_XXS-Engram-Q3_K'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/Projects/qdh-hetero-step37/attn'
LAYERS = [10, 11, 12, 13, 14, 15, 16, 19]
os.makedirs(OUT, exist_ok=True)
TD = {}
for s in sorted(glob.glob(SH + '/*.gguf')):
    for t in g.GGUFReader(s).tensors: TD[t.name] = t

def dT(name):
    t = TD[name]; ty = int(t.tensor_type)
    if len(t.shape) == 1:
        if ty in row_ref.PLAIN: return np.frombuffer(np.array(t.data).tobytes(), dtype=row_ref.PLAIN[ty][2]).astype(np.float32)
        return row_ref.dequant(np.array(t.data), ty, 1, t.shape[0])
    return row_ref.dequant(np.array(t.data), ty, t.shape[0], t.shape[1]).astype(np.float32)

for L in LAYERS:
    p = f'{OUT}/attn_L{L}.bin'
    if os.path.exists(p):
        print('skip', p); continue
    W = {n: dT(f'blk.{L}.{n}.weight') for n in ('attn_q_a', 'attn_q_b', 'attn_kv', 'attn_output_a', 'attn_output_b',
                                                'attn_norm', 'attn_q_a_norm', 'attn_kv_a_norm')}
    sinks = np.array(TD[f'blk.{L}.attn_sinks.weight'].data, np.float32)
    assert W['attn_q_a'].shape == (5120, 1280) and W['attn_q_b'].shape == (1280, 32768) and W['attn_kv'].shape == (5120, 512)
    assert W['attn_output_a'].shape == (4096, 8192) and W['attn_output_b'].shape == (8192, 5120)
    with open(p, 'wb') as f:
        f.write(b'SATN' + struct.pack('<IIi', 1, L, L))
        for n in ('attn_q_a', 'attn_q_b', 'attn_kv', 'attn_output_a', 'attn_output_b'):
            f.write(W[n].astype(np.float16).tobytes())
        for n in ('attn_norm', 'attn_q_a_norm', 'attn_kv_a_norm'):
            f.write(W[n].astype(np.float32).tobytes())
        f.write(sinks.astype(np.float32).tobytes())
    print('wrote', p, os.path.getsize(p) // (1 << 20), 'MiB', flush=True)
print('done')