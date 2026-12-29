import sys, numpy as np, torch
import qtorch; from qtorch import *
sys.path.insert(0, '/home/Projects/hotrod/Strata-living-model/tools/qdh'); import align
qtorch.DEVICE = 'cpu'; N = int(sys.argv[1]); LAST = int(sys.argv[2])
for n in ('blk.0.hc_attn_norm.weight', 'blk.3.attn_q_norm.weight', 'blk.0.ssm_norm.weight', 'blk.3.indexer.q_norm.weight', 'blk.1.ple_norm_key.weight', 'blk.0.ssm_a', 'blk.0.ssm_dt.bias'):
    print(n, 'mean', round(float(W(n).mean()), 3), 'first', [round(float(v), 3) for v in W(n)[:3]])
rec = align.read_rtr2('/mnt/nvme/qdh_hetero/host_trace2.rtr2', 2048)
ref = {}
for l in range(LAST):
    r = rec[l]; idx = np.where(r['req'] == 1)[0]; idx = idx[np.argsort(r['pos'][idx], kind='stable')]
    u, first = np.unique(r['pos'][idx], return_index=True); idx = idx[first][:N]
    ref[l] = (r['pos'][idx], r['tok'][idx], torch.from_numpy(np.ascontiguousarray(align.gather(rec, l, idx, 'x')).view(np.int16)).view(torch.bfloat16).float(),
              np.array(align.gather(rec, l, idx, 'ids'), np.int64))
ids = ref[0][1].tolist(); print('positions', ref[0][0][:5], '... contiguous:', bool((np.diff(ref[0][0]) == 1).all()))
got = {}
orig = qtorch.build_layer
def build(i, device):
    L = orig(i, device)
    L.mlp.register_forward_pre_hook(lambda m, a, i=i: got.__setitem__(i, a[0][0].float()))
    if i == LAST - 1: raise_after.append(i)
    return L
raise_after = []
class Stop(Exception): pass
def build2(i, device):
    if i >= LAST: raise Stop
    return build(i, device)
qtorch.build_layer = build2
try: forward(ids, device='cpu')
except Stop: pass
for l in range(LAST):
    x, r = got[l], ref[l][2]; cos = torch.nn.functional.cosine_similarity(x, r, dim=1)
    W_ = W(f'blk.{l}.ffn_gate_inp.weight')
    top = torch.topk(x @ W_.T, 8).indices.numpy(); same = np.mean([len(set(a) & set(b)) / 8 for a, b in zip(top, ref[l][3])])
    print(f'layer {l:2d}: cos first token {float(cos[0]):.4f} | median {float(cos.median()):.4f} | size torch {x.norm(dim=1).mean():.1f} engine {r.norm(dim=1).mean():.1f} | experts shared {100 * same:.0f}%')
