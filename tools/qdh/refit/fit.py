"""Fit the donor's return map (layers 14, then 18) against the ACTUAL NEXT WORD, not against Qwen's own experts.
The loss's gradient at the layer's expert output is carried back through the real layers above; the map takes a
preconditioned step, kept only if the loss on separate validation conversations falls.  Forward maps unchanged."""
import json, sys, time, glob, numpy as np, torch
sys.path.insert(0, '/home/Projects/qdh-m2m'); sys.path.insert(0, '/home/Projects/hotrod/Strata-living-model/tools/qdh')
import qtorch; from qtorch import T_, W, dq, cfg, M, META, norm_w; from fastdq import dequant_t
import align, row_ref, gguf
F = torch.nn.functional
CPU = '--cpu' in sys.argv              # the same code path on short text without the card, to find faults
DEV = 'cpu' if CPU else 'cuda'; qtorch.DEVICE = DEV
SMOKE = '--smoke' in sys.argv or CPU
CH, MB = 512, 4                       # tokens per sequence, sequences per GPU batch
SKIP = 16                             # first tokens of a chunk have no context: not scored
if CPU: CH, MB, SKIP = 48, 1, 4
OUT = '/home/Projects/qdh-m2m/refit'; SHARE = '/home/Projects/serving/8095-control/share'; ALIGN = '/mnt/nvme/qdh_hetero/align_loop/maps'
T0 = time.time(); torch.set_num_threads(6 if CPU else torch.get_num_threads())
def say(*a): print(f'[{(time.time() - T0) / 60:6.1f}m]', *a, flush=True)

# ---- text: training and validation conversations, none sharing a 32-word run with the held-out test texts ----
def reqs(path):
    r = align.read_rtr2(path, 2048)[14]; out = {}
    for q in np.unique(r['req']):
        m = r['req'] == q; _, i = np.unique(r['pos'][m], return_index=True); out[int(q)] = r['tok'][m][i].tolist()
    return out
test = json.load(open(OUT + '/../nextword/segs.json'))
grams = lambda ids: {tuple(ids[i:i + 32]) for i in range(0, max(0, len(ids) - 31))}
seen = set().union(*[grams(s['ids']) for s in test])
loop = reqs('/mnt/nvme/qdh_hetero/host_trace_loop_re.rtr2'); norm = reqs('/mnt/nvme/qdh_hetero/host_trace2.rtr2')
sp = json.load(open('/mnt/nvme/qdh_hetero/align_loop/report.json'))['splits']; sp = sp.get('splits', sp)
used = {int(s['name'][6:]) for s in test if s['name'].startswith('normal')}
def chunks(seqs, cap):
    out = []
    for ids in seqs:
        for a in range(0, len(ids) - CH + 1, CH):
            c = ids[a:a + CH]
            if grams(c) & seen: continue
            seen.update(grams(c)); out.append(c)
    step = max(1, len(out) / cap); return [out[int(i * step)] for i in range(min(cap, len(out)))]
rest = [q for q in norm if q not in used]
val = chunks([loop[q] for q in sp['val']] , 4) + chunks([norm[q] for q in rest[::4]], 4)
train = chunks([loop[q] for q in sp['train']], 16) + chunks([norm[q] for i, q in enumerate(rest) if i % 4], 16)
if SMOKE: train, val = train[:MB], val[:MB]
train, val = train[:len(train) // MB * MB], val[:len(val) // MB * MB]      # whole groups: positions and masks are built for MB
seqs = train + val; NT, N = len(train) * CH, len(seqs) * CH; S = len(seqs)
say(f'{len(train)} training and {len(val)} validation pieces of {CH} words')
ids_all = torch.tensor(seqs)                                                       # [S, CH]
weight = torch.ones(S, CH - 1); weight[:, :SKIP] = 0

# ---- the model, one layer at a time ----
rot = M.Qwen4ExpTextRotaryEmbedding(config=cfg).to(DEV)
pos = torch.arange(CH, device=DEV).view(1, 1, -1).expand(3, MB, -1)
dummy = torch.zeros(MB, CH, 2048, device=DEV)
PE = rot(dummy, pos)
MASK = M.create_compression_mask(config=cfg, inputs_embeds=dummy, attention_mask=None, cache=None)

class Experts(torch.nn.Module):
    """All 256 experts of a layer on the card (fp32)."""
    def __init__(self, i):
        super().__init__(); self.last = None
        g, u, d = (torch.cat([dequant_t(T_[f'blk.{i}.ffn_{n}_exps.weight'].data[a:a + 32], T_[f'blk.{i}.ffn_{n}_exps.weight'].tensor_type.name, DEV)
                              for a in range(0, 256, 32)]).half() for n in ('gate', 'up', 'down'))
        self.g, self.u, self.d = g, u, d
    def forward(self, x, ids, w):
        out = torch.zeros_like(x)
        for e in torch.unique(ids).tolist():
            r, k = torch.where(ids == e); h = x[r]
            y = F.silu(h @ self.g[e].float().T) * (h @ self.u[e].float().T)
            out = out.index_add(0, r, (y @ self.d[e].float().T) * w[r, k, None])
        self.last = out
        return out
qtorch.Experts = Experts

class PLE(torch.nn.Module):
    def __init__(self): super().__init__(); self.one = qtorch_ple()
    def forward(self, ids, cache=None, **kw): return torch.cat([self.one(ids[b:b + 1]) for b in range(len(ids))])
qtorch_ple = qtorch.TablePLE; qtorch.TablePLE = PLE

def load(i): return qtorch.build_layer(i, DEV)
def run(L, h, b):
    return L(h, position_embeddings=PE, attention_mask=MASK, conv_mask=None, cache=None, ple_input_ids=ids_all[b:b + MB].to(DEV))

def mix_and_head():
    with torch.device('meta'): mix = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    for k, v in (('hc_norm', norm_w('output_hc_norm.weight')), ('input_mix_weight_down', W('output_hc_down.weight')), ('input_mix_weight_up', W('output_hc_up.weight'))):
        mix.get_submodule(k)._parameters['weight'] = torch.nn.Parameter(v.to(DEV), requires_grad=False)
    return mix, W('output.weight').half().to(DEV)
MIX, HEAD = mix_and_head()

def head_loss(h, b, grad):
    """h: the last layer's output for sequences b.. ; returns (summed loss, words, d loss / d h)."""
    h = h.to(DEV).float().requires_grad_(grad); tgt = ids_all[b:b + MB, 1:].to(DEV); wt = weight[b:b + MB].to(DEV)
    with torch.set_grad_enabled(grad):
        z = MIX(h)[:, :-1].reshape(-1, 2048); t = tgt.reshape(-1); wf = wt.reshape(-1); total = 0.0; zg = z.detach().requires_grad_(grad)
        for a in range(0, len(t), 256):
            lg = zg[a:a + 256] @ HEAD.float().T
            l = (F.cross_entropy(lg, t[a:a + 256], reduction='none') * wf[a:a + 256]).sum(); total += float(l)
            if grad: l.backward()
        if grad: z.backward(zg.grad)
    return total, float(wf.sum()), h.grad.cpu() if grad else None

def forward_layers(a, b_, state, seq_range, hook_layer=None, hook=None, keep=None):
    """Run layers a..b_-1 on state[seq_range]; returns the output.  keep: dict layer -> saved input."""
    cur = state
    for i in range(a, b_):
        L = load(i)
        if i == hook_layer: L.mlp.register_forward_hook(hook)   # the hook must not keep the layer: it would stay on the card
        if keep is not None: keep[i] = cur
        nxt = torch.empty_like(cur)
        with torch.no_grad():
            for j in range(0, len(seq_range), MB):
                if i == hook_layer: hook.b = seq_range[j]
                nxt[j:j + MB] = run(L, cur[j:j + MB].to(DEV).float(), seq_range[j]).to(cur.dtype).cpu()
        cur = nxt; del L; torch.cuda.empty_cache()
    return cur

# ---- the layers below 14, once ----
say('running layers 0-13 once')
t = T_['token_embd.weight']
emb = dq(t, t.data[ids_all.reshape(-1).numpy()]).reshape(S, CH, 2048)
h14 = forward_layers(0, 14, emb.repeat(1, 1, 4).to(torch.bfloat16), list(range(0, S)))

# ---- the donor: router and experts from DeepSeek V4.1 ----
DS = {}
for s_ in sorted(glob.glob('/mnt/nvme/models/deepseek41-flash-1214/IQ2_XXS-Engram-Q3_K/*.gguf')):
    for tt in gguf.GGUFReader(s_).tensors: DS[tt.name] = tt
WD = torch.from_numpy(np.array(DS['blk.15.ffn_gate_inp.weight'].data, np.float32).reshape(384, 5120).copy()).to(DEV)
def ds_tensor(n, e, H=5120):
    t_ = DS[f'blk.15.ffn_{n}_exps.weight']; ff = int(t_.shape[1] if n != 'down' else t_.shape[0])
    rows, cols = (ff, H) if n != 'down' else (H, ff)
    return torch.from_numpy(row_ref.dequant(np.array(t_.data[e]).view(np.uint8).reshape(rows, -1), int(t_.tensor_type), rows, cols).copy()).to(DEV)
def donor(layer, x):
    """x [n, 2048] (the host's expert input) -> the donor's expert output [n, 5120] and its 6 weights."""
    m = lambda n: torch.from_numpy(np.load(f'{ALIGN}/a{layer}_b15_fwd_{n}.npy').astype(np.float32)).to(DEV)
    Wf, mi, mo = m('W'), m('in_mean'), m('out_mean')
    q = torch.cat([(x[a:a + 4096].to(DEV) - mi) @ Wf + mo for a in range(0, len(x), 4096)]).cpu()
    lg = torch.cat([q[a:a + 4096].to(DEV) @ WD.T for a in range(0, len(q), 4096)]).cpu()
    w, ids = torch.softmax(lg, 1).topk(6, 1); w = w / w.sum(1, keepdim=True)
    ye = torch.zeros(len(q), 5120); es = torch.unique(ids).tolist()
    for c, e in enumerate(es):
        r, k = torch.where(ids == e); G, U, D = (ds_tensor(n, e) for n in ('gate', 'up', 'down'))
        for a in range(0, len(r), 2048):
            qq = q[r[a:a + 2048]].to(DEV)
            ye.index_add_(0, r[a:a + 2048], (((F.silu(qq @ G.T) * (qq @ U.T)) @ D.T) * w[r[a:a + 2048], k[a:a + 2048], None].to(DEV)).cpu())
        if c % 96 == 0: say(f'  donor experts for layer {layer}: {c}/{len(es)}')
    return ye, w

def share_rule(host_w, donor_w, min_donor=1):
    """k_share of the engine, token by token (the running means of each rank's weight)."""
    hw = np.sort(host_w.numpy(), 1)[:, ::-1]; hw = hw / hw.sum(1, keepdims=True); dw = donor_w.numpy()
    uh = np.zeros(8); ud = np.zeros(6); cnt = 0; out = np.zeros(len(hw), np.float32)
    kept = lambda n: 8 if n <= 1 else 8 - ((n - 1) * 7 * 2 + 5) // 10
    for t_ in range(len(hw)):
        q, d = hw[t_], dw[t_]; m = min_donor
        if cnt > 0:
            for i in range(m, 6):
                j = 7 if i == 0 else kept(i + 1)
                if j >= 8 or ud[i] <= 0 or uh[j] <= 0 or not d[i] * cnt / ud[i] > q[j] * cnt / uh[j]: break
                m += 1
        take = q[kept(m):].sum() if m > 1 else (q[7] / (1 + q[7]) if m == 1 else 0.0)
        out[t_] = take; uh += q; ud += d; cnt += 1
    return torch.from_numpy(out)

class Hook:
    """Adds share * (y - routed) to the layer's expert output; y = (ye - in_mean) @ W + out_mean."""
    def __init__(self, ye, share, Wm, mi, mo):
        self.ye, self.share, self.W, self.mi, self.mo = ye, share, Wm, mi, mo
        self.noise = False   # control with no DeepSeek: a random push of the same size at the same words
    def __call__(self, mod, inp, out):
        a, z = self.b * CH, (self.b + MB) * CH; n = out.shape[0] * out.shape[1]
        routed = mod.experts.last.reshape(out.shape)
        y = ((self.ye[a:z].to(DEV) - self.mi) @ self.W + self.mo).reshape(out.shape)
        d = self.share[a:z].to(DEV).reshape(out.shape[0], CH, 1) * (y - routed)
        if self.noise:
            g = torch.Generator(device=DEV).manual_seed(1000 + self.b)
            r = torch.randn(d.shape, generator=g, device=DEV)
            d = r * d.norm(dim=-1, keepdim=True) / r.norm(dim=-1, keepdim=True)
        return out + d

def val_loss(layer, state_in, hook):
    """state_in: the input of `layer` for all sequences; loss per word on the validation sequences."""
    rng = list(range(len(train), S))
    hh = state_in[len(train):]
    if hook is None: out = forward_layers(layer, 40, hh, rng)
    else: out = forward_layers(layer, 40, hh, rng, layer, hook)
    tot = n = 0.0
    for j in range(0, len(rng), MB):
        l, c, _ = head_loss(out[j:j + MB], rng[j], False); tot += l; n += c
    return tot / n

def fit(layer, h_in, saved=False):
    say(f'layer {layer}: collecting the host expert input, outputs and router weights')
    L = load(layer); x = torch.empty(N, 2048); hw = torch.empty(N, 8); routed = torch.empty(N, 2048, dtype=torch.bfloat16)
    def grab(mod, inp, out):
        a, z = grab.b * CH, (grab.b + MB) * CH; xx = inp[0].reshape(-1, 2048).float()
        x[a:z] = xx.cpu(); hw[a:z] = mod.gate(xx)[1].float().cpu(); routed[a:z] = mod.experts.last.to(torch.bfloat16).cpu()
    k = L.mlp.register_forward_hook(grab)
    with torch.no_grad():
        for b in range(0, S, MB): grab.b = b; run(L, h_in[b:b + MB].to(DEV).float(), b)
    del L, k; torch.cuda.empty_cache()
    ye, dw = donor(layer, x); share = share_rule(hw, dw)
    say(f'layer {layer}: mean donor share {float(share.mean()):.3f}')
    if saved:      # this layer was already fitted: only rebuild its donor outputs and take the saved map
        return Hook(ye, share, *(torch.from_numpy(np.load(f'{OUT}/a{layer}_b15_ret_{n}.npy')).to(DEV) for n in ('W', 'in_mean', 'out_mean')))
    mk = lambda n: torch.from_numpy(np.load(f'{SHARE}/a{layer}_b15_ret_{n}.npy').astype(np.float32)).to(DEV)
    Wm, mi, mo = mk('W'), mk('in_mean'), mk('out_mean')
    off = val_loss(layer, h_in, None); say(f'layer {layer}: validation loss, donor off   {off:.4f}')
    hook = Hook(ye, share, Wm, mi, mo)
    old = val_loss(layer, h_in, hook); say(f'layer {layer}: validation loss, old map     {old:.4f}')
    sc = share[:, None]
    rms_r = float(routed[:NT].float().pow(2).mean().sqrt())
    # Start BLANK: nothing carried over from the map that imitated Qwen's experts.  The only per-word signal is DeepSeek's output;
    # what the map says about it is learned from the next-word score alone.  (The constant term starts at Qwen's mean output.)
    Wm = torch.zeros_like(Wm); mi = ye[:NT].mean(0).to(DEV); mo = routed[:NT].float().mean(0).to(DEV)
    hook.W, hook.mi, hook.mo = Wm, mi, mo
    A = torch.cat([ye - mi.cpu(), torch.ones(N, 1)], 1)
    blank = val_loss(layer, h_in, hook); say(f'layer {layer}: validation loss, blank map   {blank:.4f}')
    best, step = blank, 0.08
    K = torch.zeros(5121, 5121, device=DEV, dtype=torch.float64)
    for a in range(0, NT, 2048):
        B = (A[a:min(a + 2048, NT)] * sc[a:min(a + 2048, NT)]).to(DEV).double(); K += B.T @ B
    lam = float(torch.diagonal(K)[:5120].mean())
    K += lam * torch.eye(5121, dtype=torch.float64, device=DEV)
    chol = torch.linalg.cholesky(K); del K
    for it in range(2 if SMOKE else 12):
        keep = {}; rng = list(range(len(train)))
        hook.W, hook.mo = Wm, mo
        out = forward_layers(layer, 40, h_in[:len(train)], rng, layer, hook, keep)
        grad = torch.empty(len(train), CH, 8192); tot = n = 0.0
        for j in range(0, len(train), MB):
            l, c, g = head_loss(out[j:j + MB], j, True); grad[j:j + MB] = g; tot += l; n += c
        say(f'layer {layer} step {it}: training loss {tot / n:.4f}; carrying the gradient down')
        del out
        G = None
        for i in range(39, layer - 1, -1):
            L = load(i)
            if i == layer:
                mlp_grad = torch.empty(NT, 2048)
                def tap(mod, inp, o):
                    hook.b = tap.b; o2 = hook(mod, inp, o); a, z = tap.b * CH, (tap.b + MB) * CH
                    o2.register_hook(lambda g_: mlp_grad.__setitem__(slice(a, z), g_.reshape(-1, 2048).float().cpu()))
                    return o2
                L.mlp.register_forward_hook(tap)
            for j in range(0, len(train), MB):
                h = keep[i][j:j + MB].to(DEV).float().requires_grad_(True)
                if i == layer: tap.b = j
                run(L, h, j).backward(grad[j:j + MB].to(DEV)); grad[j:j + MB] = h.grad.cpu()
            del L; torch.cuda.empty_cache()
        R = torch.zeros(5121, 2048, device=DEV, dtype=torch.float64)
        for a in range(0, NT, 2048):
            z = min(a + 2048, NT); R += (A[a:z] * sc[a:z]).to(DEV).double().T @ mlp_grad[a:z].to(DEV).double()
        D = -torch.cholesky_solve(R, chol).float()
        moved = 0.0
        for a in range(0, NT, 2048):
            z = min(a + 2048, NT); moved += float(((A[a:z].to(DEV) @ D) * sc[a:z].to(DEV)).pow(2).sum())
        unit = rms_r / max((moved / (NT * 2048)) ** 0.5, 1e-12)          # scales the step so 1.0 = Qwen's own output size
        won = False
        for trial in range(3):
            W2, mo2 = Wm + step * unit * D[:5120], mo + step * unit * D[5120]
            hook.W, hook.mo = W2, mo2
            v = val_loss(layer, h_in, hook)
            say(f'layer {layer} step {it}: validation loss {v:.4f} (best {best:.4f}, off {off:.4f}), step size {step:.3f}')
            if v < best - 1e-4: best, Wm, mo, won = v, W2, mo2, True; step *= 1.5; break
            step /= 3
        if won and not SMOKE:
            for nm, val_ in (('W', Wm), ('in_mean', mi), ('out_mean', mo)): np.save(f'{OUT}/a{layer}_b15_ret_{nm}.npy', val_.cpu().numpy().astype(np.float32))
        if not won: break
    perm = torch.roll(torch.arange(N), CH * 2 + 137)
    hook.W, hook.mo = Wm, mo; hook.ye = ye[perm]; shuf = val_loss(layer, h_in, hook); hook.ye = ye
    hook.noise = True; rand = val_loss(layer, h_in, hook); hook.noise = False
    say(f'layer {layer} DONE: off {off:.4f} | copy map {old:.4f} | blank start {blank:.4f} | new map {best:.4f} | new map with shuffled donor {shuf:.4f} | same-size random push, no DeepSeek {rand:.4f}')
    return hook

h14 = h14.contiguous()
hook14 = fit(14, h14, saved='--from18' in sys.argv)
if not SMOKE:
    say('layers 14-17 with the new map, for layer 18')
    h18 = forward_layers(14, 18, h14, list(range(S)), 14, hook14)
    fit(18, h18)
say('finished')
