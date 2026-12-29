"""Qwen4-35B (the engine's GGUF) run layer by layer in PyTorch, for gradients the engine cannot give."""
import os, glob, sys, time, numpy as np, torch
sys.path.insert(0, '/home/Projects/llama-pinned/gguf-py'); import gguf
from transformers.models.qwen4_exp import configuration_qwen4_exp as C, modeling_qwen4_exp as M

T_ = {}; META = {}
for i, s in enumerate(sorted(glob.glob(os.environ.get('QWEN_GGUF', '/mnt/nvme/strata-data/models/qwen4-35b-a3b-heretic-v3-gsq-rco/*Q4_K_XL-000*.gguf')))):
    r = gguf.GGUFReader(s)
    for t in r.tensors: T_[t.name] = t
    if i == 0:
        for k in ('ple.layer_multipliers', 'ple.head_offsets', 'ple.head_vocab_sizes'): META[k] = r.fields['qwen4exp.' + k].contents()

def dq(t, data=None):
    data = t.data if data is None else data
    ty = t.tensor_type
    if ty.name == 'F32': return torch.from_numpy(np.array(data, np.float32))
    if ty.name == 'F16': return torch.from_numpy(np.array(data, np.float16).astype(np.float32))
    if ty.name == 'BF16':
        a = np.ascontiguousarray(data).view(np.uint16); return torch.from_numpy(a.copy().view(np.int16)).view(torch.bfloat16).float()
    a = np.ascontiguousarray(data)
    return torch.from_numpy(np.asarray(gguf.quants.dequantize(a.reshape(-1, a.shape[-1]), ty), np.float32).reshape(*a.shape[:-1], -1))
W = lambda n: dq(T_[n])

def untile(x, dim, d):   # undo the converter's value-head reorder (16 key heads, 2 value heads each): (2,16,d) -> (16,2,d)
    s = list(x.shape); y = x.reshape(*s[:dim], 2, 16, d, *s[dim + 1:]); p = list(range(y.ndim)); p[dim], p[dim + 1] = dim + 1, dim
    return y.permute(*p).contiguous().reshape(s)

cfg = C.Qwen4ExpTextConfig(vocab_size=248320, hidden_size=2048, num_hidden_layers=40, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
    num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512, shared_expert_intermediate_size=512, hc_count=4, hc_lowrank=256,
    rms_norm_eps=1e-6, rope_parameters={'rope_type': 'default', 'rope_theta': 1e7, 'partial_rotary_factor': 0.25, 'mrope_section': [11, 11, 10], 'mrope_interleaved': True},
    linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=16, linear_num_value_heads=32,
    ple_layer_ids=[2], ple_embed_dim=2048, eos_token_id=248044, ple_conv_kernel_size=4, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
    indexer_budget=2048, indexer_compress_ratio=4, layer_types=['full_attention' if i % 4 == 3 else 'linear_attention' for i in range(40)],
    ngram_vocab_size_base=10_000_000, output_gate_type='sigmoid')
cfg._attn_implementation = 'sdpa'

def norm_w(n):   # these norms multiply by (1 + w) here and by w in the file
    return W(n) - 1.0

def hc(prefix, sd, name):
    di = W(f'{prefix}_down_inject.weight')
    sd[f'{name}.hc_norm.weight'] = norm_w(f'{prefix}_norm.weight')
    sd[f'{name}.input_mix_weight_down.weight'] = di[:256]
    sd[f'{name}.input_mix_weight_up.weight'] = W(f'{prefix}_up.weight')
    sd[f'{name}.block_inject_weight.weight'] = di[256:]

def layer_weights(i):
    p = f'blk.{i}.'; sd = {}
    hc(p + 'hc_attn', sd, 'attn_hyper_connection'); hc(p + 'hc_ffn', sd, 'mlp_hyper_connection')
    sd['mlp.gate.weight'] = W(p + 'ffn_gate_inp.weight')
    sd['mlp.shared_expert.gate_proj.weight'] = W(p + 'ffn_gate_shexp.weight')
    sd['mlp.shared_expert.up_proj.weight'] = W(p + 'ffn_up_shexp.weight')
    sd['mlp.shared_expert.down_proj.weight'] = W(p + 'ffn_down_shexp.weight')
    sd['mlp.shared_expert_gate.weight'] = W(p + 'ffn_gate_inp_shexp.weight').reshape(1, -1)
    if cfg.layer_types[i] != 'full_attention' and p + 'ssm_out.weight' in T_:
        qz = W(p + 'attn_qkv_gate.weight'); ba = W(p + 'ssm_beta_alpha.weight'); conv = W(p + 'ssm_conv1d.weight').reshape(8192, 4)
        n = 'linear_attn.'
        sd[n + 'in_proj_qkv.weight'] = torch.cat([qz[:4096], untile(qz[4096:8192], 0, 128)])
        sd[n + 'in_proj_z.weight'] = untile(qz[8192:], 0, 128)
        sd[n + 'in_proj_b.weight'] = untile(ba[:32], 0, 1); sd[n + 'in_proj_a.weight'] = untile(ba[32:], 0, 1)
        sd[n + 'conv1d.weight'] = torch.cat([conv[:4096], untile(conv[4096:], 0, 128)]).unsqueeze(1)
        sd[n + 'out_proj.weight'] = untile(W(p + 'ssm_out.weight'), 1, 128)
        sd[n + 'A_log'] = torch.log(-untile(W(p + 'ssm_a').reshape(32), 0, 1)); sd[n + 'dt_bias'] = untile(W(p + 'ssm_dt.bias').reshape(32), 0, 1)
        sd[n + 'norm.weight'] = W(p + 'ssm_norm.weight')
    else:
        n = 'self_attn.'
        for h, g in (('q_proj', 'attn_q'), ('k_proj', 'attn_k'), ('v_proj', 'attn_v'), ('o_proj', 'attn_output')): sd[n + h + '.weight'] = W(p + g + '.weight')
        sd[n + 'q_norm.weight'] = norm_w(p + 'attn_q_norm.weight'); sd[n + 'k_norm.weight'] = norm_w(p + 'attn_k_norm.weight')
        sd[n + 'indexer.index_qk_proj.weight'] = torch.cat([W(p + 'indexer.q_proj.weight'), W(p + 'indexer.k_proj.weight')])
        sd[n + 'indexer.q_layernorm.weight'] = norm_w(p + 'indexer.q_norm.weight'); sd[n + 'indexer.k_layernorm.weight'] = norm_w(p + 'indexer.k_norm.weight')
    if p + 'ple_key.weight' in T_:
        sd['ple.key_proj.weight'] = W(p + 'ple_key.weight'); sd['ple.value_proj.weight'] = W(p + 'ple_value.weight')
        for h, g in (('norm_key', 'ple_norm_key'), ('norm_query', 'ple_norm_query'), ('norm_conv', 'ple_norm_conv')): sd[f'ple.{h}.weight'] = norm_w(p + g + '.weight')
        sd['ple.conv1d.weight'] = W(p + 'ple_conv1d.weight').reshape(8192, 1, 4)
    return sd

class Experts(torch.nn.Module):
    """Only the experts these rows route to are unpacked and held."""
    def __init__(self, i): super().__init__(); self.i = i
    def forward(self, x, ids, w):
        out = torch.zeros_like(x)
        for e in torch.unique(ids).tolist():
            r, k = torch.where(ids == e)
            g, u, d = (dq(T_[f'blk.{self.i}.ffn_{n}_exps.weight'], T_[f'blk.{self.i}.ffn_{n}_exps.weight'].data[e]).to(x.device) for n in ('gate', 'up', 'down'))
            h = x[r]; y = torch.nn.functional.silu(h @ g.T) * (h @ u.T)
            out = out.index_add(0, r, (y @ d.T) * w[r, k, None])
        return out

PLE_SHIFT = None
def build_layer(i, device):
    with torch.device('meta'): L = M.Qwen4ExpTextDecoderLayer(cfg, i)
    L.mlp.experts = Experts(i)
    sd = layer_weights(i)
    if L.ple is not None and os.environ.get('NO_PLE'):
        L.ple = None; sd = {k: v for k, v in sd.items() if not k.startswith('ple.')}
    if L.ple is not None:
        L.ple.ple_embedding = TablePLE()
    have = {k for k, _ in L.named_parameters()}
    missing = have - set(sd); extra = set(sd) - have
    assert not missing and not extra, (i, sorted(missing), sorted(extra))
    for k, v in sd.items():
        mod = L.get_submodule(k.rsplit('.', 1)[0]) if '.' in k else L; leaf = k.rsplit('.', 1)[-1]
        assert mod._parameters[leaf].shape == v.shape, (i, k, mod._parameters[leaf].shape, v.shape)
        mod._parameters[leaf] = torch.nn.Parameter(v.to(device), requires_grad=False)
    for n, b in list(L.named_buffers()):
        assert b.device.type != 'meta', (i, 'buffer left on meta', n)
    return L.eval()

class TablePLE(torch.nn.Module):
    """The library's hashing, reading the 160M-row table from the file by row."""
    def __init__(self):
        super().__init__()
        self.mult = torch.tensor(META['ple.layer_multipliers']); self.sizes = torch.tensor(META['ple.head_vocab_sizes']); self.off = torch.tensor(META['ple.head_offsets'])
    def forward(self, ids, cache=None, **kw):
        ids = ids.cpu()[0]; eos = 248044; n = len(ids)
        sh = [ids]
        for s in (1, 2):
            out = []; start = 0
            for p in range(n):
                out.append(int(ids[p - s]) if p - s >= start else eos)
                if int(ids[p]) == eos: start = p + 1
            sh.append(torch.tensor(out))
        blocks = []
        for gram in (2, 3):
            a = (gram - 2) * 8; m = sh[0] * self.mult[0]
            for pos in range(1, gram): m = torch.bitwise_xor(m, sh[pos] * self.mult[pos])
            blocks.append(torch.remainder(m[:, None], self.sizes[a:a + 8]) + self.off[a:a + 8])
        rows = torch.cat(blocks, 1).numpy()
        t = T_['per_layer_token_embd.weight']
        v = dq(t, t.data[rows.reshape(-1)]).reshape(1, n, -1)
        return v.to(DEVICE)

DEVICE = 'cuda'
def forward(ids, device='cuda', log=False):
    """ids: list of token ids.  Returns (the final hidden state [1,T,2048], embeddings dtype float32)."""
    t = T_['token_embd.weight']
    cols = dq(t, t.data[np.array(ids)])
    x = cols.to(device).unsqueeze(0)
    pos = torch.arange(len(ids), device=device).view(1, 1, -1).expand(3, 1, -1)

    rot = M.Qwen4ExpTextRotaryEmbedding(config=cfg).to(device)
    pe = rot(x, pos)
    mask = M.create_compression_mask(config=cfg, inputs_embeds=x, attention_mask=None, cache=None)
    ple_ids = torch.tensor([ids], device=device)
    h = x.repeat(1, 1, 4)
    t0 = time.time()
    for i in range(40):
        L = build_layer(i, device)
        with torch.no_grad():
            h = L(h, position_embeddings=pe, attention_mask=mask, conv_mask=None, cache=None, ple_input_ids=ple_ids)
        del L; torch.cuda.empty_cache()
        if log: print(f'layer {i} done, {time.time() - t0:.0f}s, |h| {h.norm(dim=-1).mean():.1f}', flush=True)
    with torch.device('meta'): mix = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    for k, v in (('hc_norm', norm_w('output_hc_norm.weight')), ('input_mix_weight_down', W('output_hc_down.weight')), ('input_mix_weight_up', W('output_hc_up.weight'))):
        mix.get_submodule(k)._parameters['weight'] = torch.nn.Parameter(v.to(device), requires_grad=False)
    with torch.no_grad(): return mix(h)
