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

# ---- text: correct replies only, scored on the reply words only ----
D_ = json.load(open(OUT + '/think_data.json'))
train, val = D_['train'], D_['val']
if SMOKE: train, val = train[:MB], val[:MB]
seqs = [o['ids'][:CH] for o in train + val]; NT, N = len(train) * CH, len(seqs) * CH; S = len(seqs)
ids_all = torch.tensor(seqs)
MASKW = torch.zeros(S, CH - 1)                       # a word counts when the NEXT word belongs to the reply
for k, o in enumerate(train + val): MASKW[k, max(SKIP, o['start'] - 1):] = 1
weight = MASKW.clone()
say(f'{len(train)} fit and {len(val)} check replies, {int(MASKW[:len(train)].sum())} and {int(MASKW[len(train):].sum())} reply words')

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

def share_rule(host_w, donor_w, min_donor=0):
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

def per_word(layer, state_in, hook):
    """Qwen's probability of the true word and whether its first guess is right, for every position."""
    rng = list(range(S))
    out = forward_layers(layer, 40, state_in, rng) if hook is None else forward_layers(layer, 40, state_in, rng, layer, hook)
    P = torch.zeros(S, CH - 1); R = torch.zeros(S, CH - 1)
    with torch.no_grad():
        for j in range(0, S, MB):
            z = MIX(out[j:j + MB].to(DEV).float())[:, :-1].reshape(-1, 2048); t = ids_all[j:j + MB, 1:].to(DEV).reshape(-1)
            p = torch.zeros(len(t)); r = torch.zeros(len(t))
            for a in range(0, len(t), 256):
                lp = torch.log_softmax(z[a:a + 256] @ HEAD.float().T, -1)
                p[a:a + 256] = lp.gather(1, t[a:a + 256, None])[:, 0].exp().cpu(); r[a:a + 256] = (lp.argmax(1) == t[a:a + 256]).float().cpu()
            P[j:j + MB] = p.reshape(-1, CH - 1); R[j:j + MB] = r.reshape(-1, CH - 1)
    return P, R

def plain(P, R):
    m = MASKW[len(train):]
    return float(-(P[len(train):].clamp_min(1e-30).log() * m).sum() / m.sum()), float(100 * (R[len(train):] * m).sum() / m.sum())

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
    hook = Hook(ye, share, Wm, mi, mo)
    Poff, Roff = per_word(layer, h_in, None)
    weight[:] = MASKW * (1 - Poff).clamp_min(0.05)          # words Qwen is unsure or wrong about count most
    say(f'layer {layer}: Qwen alone on check replies: loss {plain(Poff, Roff)[0]:.4f}, first guess right {plain(Poff, Roff)[1]:.1f}%')
    off = val_loss(layer, h_in, None); old = val_loss(layer, h_in, hook)
    Pold, Rold = per_word(layer, h_in, hook)
    say(f'layer {layer}: with the old map:            loss {plain(Pold, Rold)[0]:.4f}, first guess right {plain(Pold, Rold)[1]:.1f}%')
    say(f'layer {layer}: unsure-word score: donor off {off:.4f} | old map {old:.4f}')
    sc = share[:, None]
    rms_r = float(routed[:NT].float().pow(2).mean().sqrt())
    A = torch.cat([ye - mi.cpu(), torch.ones(N, 1)], 1)
    W0, mo0 = Wm.clone(), mo.clone()
    def applied(Wd, bd):     # size of a map's push on the fit words (share included)
        t_ = 0.0
        for a in range(0, NT, 2048):
            z = min(a + 2048, NT); t_ += float((((A[a:z, :5120].to(DEV) @ Wd) + bd) * sc[a:z].to(DEV)).pow(2).sum())
        return (t_ / (NT * 2048)) ** 0.5
    y_old = 0.0
    for a in range(0, NT, 2048):
        z = min(a + 2048, NT); y_old += float(((A[a:z, :5120].to(DEV) @ W0 + mo0 - routed[a:z].to(DEV).float()) * sc[a:z].to(DEV)).pow(2).sum())
    LIMIT = (y_old / (NT * 2048)) ** 0.5                     # may move no further than the old map's own correction is big
    best, step = old, 0.08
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
            far = applied(W2 - W0, mo2 - mo0) / max(LIMIT, 1e-12)
            if far > 1: W2, mo2 = W0 + (W2 - W0) / far, mo0 + (mo2 - mo0) / far
            hook.W, hook.mo = W2, mo2
            v = val_loss(layer, h_in, hook)
            say(f'layer {layer} step {it}: validation loss {v:.4f} (best {best:.4f}, off {off:.4f}), step size {step:.3f}')
            if v < best - 1e-4: best, Wm, mo, won = v, W2, mo2, True; step *= 1.5; break
            step /= 3
        if won and not SMOKE:
            for nm, val_ in (('W', Wm), ('in_mean', mi), ('out_mean', mo)): np.save(f'{OUT}/think/a{layer}_b15_ret_{nm}.npy', val_.cpu().numpy().astype(np.float32))
        if not won: break
    hook.W, hook.mo = Wm, mo
    Pn, Rn = per_word(layer, h_in, hook)
    say(f'layer {layer}: with the new map:            loss {plain(Pn, Rn)[0]:.4f}, first guess right {plain(Pn, Rn)[1]:.1f}%')
    perm = torch.roll(torch.arange(N), CH * 2 + 137); hook.ye = ye[perm]; shuf = val_loss(layer, h_in, hook); hook.ye = ye
    hook.noise = True; rand = val_loss(layer, h_in, hook); hook.noise = False
    say(f'layer {layer} DONE (unsure-word score): off {off:.4f} | old map {old:.4f} | new map {best:.4f} | new map, shuffled donor {shuf:.4f} | same-size random push {rand:.4f} | moved {applied(Wm - W0, mo - mo0) / LIMIT:.2f} of the limit')
    return hook

h14 = h14.contiguous()
fit(14, h14)
say('finished')
