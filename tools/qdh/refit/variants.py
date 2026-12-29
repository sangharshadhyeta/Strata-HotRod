import sys, numpy as np, torch
import qtorch; from qtorch import *
sys.path.insert(0, '/home/Projects/hotrod/Strata-living-model/tools/qdh'); import align
qtorch.DEVICE = 'cpu'; N = 64
rec = align.read_rtr2('/mnt/nvme/qdh_hetero/host_trace2.rtr2', 2048); r = rec[0]
idx = np.where(r['req'] == 1)[0]; idx = idx[np.argsort(r['pos'][idx], kind='stable')]; _, f = np.unique(r['pos'][idx], return_index=True); idx = idx[f][:N]
ids = r['tok'][idx].tolist(); ref = torch.from_numpy(np.ascontiguousarray(align.gather(rec, 0, idx, 'x')).view(np.int16)).view(torch.bfloat16).float()
t = T_['token_embd.weight']; emb = dq(t, t.data[np.array(ids)])
print('embedding type', t.tensor_type.name, 'shape', tuple(emb.shape), 'norm', round(float(emb.norm(dim=1).mean()), 3))
pos = torch.arange(N).view(1, 1, -1).expand(3, 1, -1); x = emb.unsqueeze(0); pe = M.Qwen4ExpTextRotaryEmbedding(config=cfg)(x, pos)
L = build_layer(0, 'cpu'); base = {k: v.clone() for k, v in L.state_dict().items() if not k.startswith('mlp.experts')}
def run(change=None, e=x):
    for k, v in base.items(): L.get_parameter(k).data.copy_(v)
    if change: change(L.get_parameter)
    got = {}
    h = L.mlp.register_forward_pre_hook(lambda m, a: got.__setitem__(0, a[0][0].float()))
    with torch.no_grad(): L(e.repeat(1, 1, 4), position_embeddings=pe, attention_mask=None, conv_mask=None, cache=None)
    h.remove(); c = torch.nn.functional.cosine_similarity(got[0], ref, dim=1)
    return f'first {float(c[0]):.4f}  median {float(c.median()):.4f}'
def add(name, d):
    return lambda P: P(name).data.add_(d)
P0 = 'linear_attn.'
def rows(name, a, b):   # swap two row blocks
    def f(P):
        p = P(name).data; t_ = p[a].clone(); p[a] = p[b]; p[b] = t_
    return f
def retile(name, dim, lo, d, times):   # undo (times=-1) or repeat the value-head reorder
    def f(P):
        p = P(name).data
        if name.endswith('out_proj.weight'): p.copy_(untile(p.clone(), 1, d) if times == 1 else p.reshape(2048, 16, 2, d).permute(0, 2, 1, 3).reshape(2048, 4096))
    return f
A='attn_hyper_connection.'; B='mlp_hyper_connection.'
def W0(n): return W('blk.0.'+n)
def split(P, pre, h, order):
    di = W0(pre + '_down_inject.weight')
    d, i = (di[4:], di[:4]) if order == 'inject_first' else (di[:256], di[256:])
    P(h + 'input_mix_weight_down.weight').data.copy_(d); P(h + 'block_inject_weight.weight').data.copy_(i)
both = lambda P: (split(P, 'hc_attn', A, 'inject_first'), split(P, 'hc_ffn', B, 'inject_first'))
print('as loaded               ', run())
print('inject rows come first  ', run(both))
print('conv taps reversed      ', run(lambda P: P(P0 + 'conv1d.weight').data.copy_(P(P0 + 'conv1d.weight').data.flip(-1).clone())))
print('attn hc norm = file     ', run(lambda P: P(A + 'hc_norm.weight').data.copy_(W0('hc_attn_norm.weight'))))
print('both hc norms = file    ', run(lambda P: (P(A + 'hc_norm.weight').data.copy_(W0('hc_attn_norm.weight')), P(B + 'hc_norm.weight').data.copy_(W0('hc_ffn_norm.weight')))))
print('both = file, inject 1st ', run(lambda P: (both(P), P(A + 'hc_norm.weight').data.copy_(W0('hc_attn_norm.weight')), P(B + 'hc_norm.weight').data.copy_(W0('hc_ffn_norm.weight')))))
E2 = emb
for n in ('attn_qkv_gate', 'ssm_out', 'hc_attn_up', 'hc_attn_down_inject'):
    t = T_['blk.0.' + n + '.weight']; print(n, t.tensor_type.name, list(t.shape), 'std', round(float(W0(n + '.weight').std()), 4))
