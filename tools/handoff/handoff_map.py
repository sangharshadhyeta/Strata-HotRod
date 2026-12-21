"""The MAP HAND-OFF (user: the maps give DeepSeek the coarse state, its stand-ins only correct it and read on, so at the switch there is no prefill to wait for).
   make_hybrid(prefix_text, qwen_session, head_slot, out_bin, ds_ids_prefix, tail)  ->  a DS4SLOT1 file + .meta that the engine ADOPTs:
     tokens = head ids + the prefix ids, cut at an EVEN P0 (every ratio-2 group complete) at least `tail` tokens short of the end;
     source rows: the HEAD's native rows (template + question, read by DeepSeek itself), then the MAPPED rows for the prefix text (Qwen session -> saved Qwen-only maps);
     window rings and compressor groups blank; no checkpoints.  The index keys of mapped rows are zeros (not mapped yet): reported.

   device=None (default): the original numpy/CPU arithmetic, byte-for-byte as before.
   device="cpu" | "cuda" | "auto": the numeric stages (unrope, QSA mean, MLP, FP4 quant) run as torch ops on that device.
     Parsing, tokenizer alignment and the session read stay on the CPU in every mode."""
import sys, os, struct, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.append("/usr/local/lib64/python3.9/site-packages")
import align, strsess, ds4slot, build_hybrid as BH
QV = align.Vocab(os.environ.get("HANDOFF_QTOK", "/home/Projects/serving/qwen4-rco-pack/pack_hcbf16/tokenizer")); DV = align.Vocab(os.environ.get("HANDOFF_DTOK", "/mnt/nvme/strata-data/packs/ds1214/tokenizer"))
QSA = list(range(3, 40, 4)); MAPS = {2: "map_src2.pt", 8: "map_src8.pt", 14: "map_src14.pt", 20: "map_src20.pt"}; FEATS = os.environ.get("HANDOFF_FEATS", "/mnt/nvme/strata-data/transfer/feats").rstrip("/") + "/"
FP4, FP4P = BH.FP4, BH.FP4P
def load_map(name):
    m = torch.load(FEATS + name, map_location="cpu", weights_only=False)
    net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(m["inw"], m["H"]), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(m["H"], 512)); net.load_state_dict(m["net"]); net.eval(); return m, net
def read_meta_tokens(meta_path):
    b = open(meta_path, "rb").read(); il = struct.unpack("<Q", b[8:16])[0]; o = 16 + il + 8; n = struct.unpack("<Q", b[o:o + 8])[0]; o += 8
    return np.frombuffer(b[o:o + 4 * n], dtype="<i4").astype(np.int64), b[16:16 + il]
_NETS = {}
def cached_map(name):
    if name not in _NETS: _NETS[name] = load_map(name)
    return _NETS[name]
_NETS_DEV = {}
def map_on(name, dev):
    """(m, net) with the MLP and its normalisation constants on `dev` (copied once per device)."""
    key = (name, str(dev))
    if key not in _NETS_DEV:
        import copy
        m, net = cached_map(name); netd = copy.deepcopy(net).to(dev).eval()
        md = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in m.items()}
        _NETS_DEV[key] = (md, netd)
    return _NETS_DEV[key]

def resolve_device(device):
    if device == "auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)

# ---- device arithmetic: the same operations as strsess.unrope_keys / ds4slot.quant_fp4_rows, in torch
def unrope_dev(K, c, s):
    """K float32 [n, 2, 256] on device; c, s float32 [n, n_rot/2]: strsess.unrope_keys' arithmetic."""
    half = strsess.N_ROT // 2; n_rot = strsess.N_ROT
    out = K.clone(); a = K[..., :half]; b = K[..., half:n_rot]; c3 = c[:, None, :]; s3 = s[:, None, :]
    out[..., :half] = a * c3 + b * s3
    out[..., half:n_rot] = -a * s3 + b * c3
    return out
def _e4m3_round_dev(v):
    """ds4slot.e4m3_round in float64 torch."""
    a = v.abs(); mant, ex = torch.frexp(a); e = ex.to(torch.float64) - 1
    # powers of two come from an exact host table: torch.ldexp on CUDA is not exact for negative exponents (2^-4 -> 0.06249999999999999)
    pow2 = torch.tensor([2.0 ** k for k in range(-40, 41)], dtype=torch.float64, device=a.device)
    k = torch.clamp(e - 3 + 40, 0, 80).to(torch.int64)
    step = torch.where(e < -6, torch.full_like(a, 2.0 ** -9), pow2[k])
    r = torch.round(a / step) * step
    r = torch.where(a == 0, torch.zeros_like(r), r); r = torch.clamp(r, max=448.0)
    return torch.copysign(r, v)
def _e2m1_round_dev(v):
    """ds4slot.e2m1_round: first matching threshold wins (np.select order)."""
    a = v.abs(); r = torch.full_like(a, 6.0)
    for cond, val in reversed([(a <= 0.25, 0.0), (a < 0.75, 0.5), (a <= 1.25, 1.0), (a < 1.75, 1.5), (a <= 2.5, 2.0), (a < 3.5, 3.0), (a <= 5.0, 4.0)]):
        r = torch.where(cond, torch.full_like(a, val), r)
    return torch.copysign(r, v)
def _e2m1_code_dev(q):
    a = q.abs()
    m = torch.where(a <= 1.5, (a * 2.0).to(torch.int32), torch.where(a <= 2.0, torch.full_like(a, 4, dtype=torch.int32), torch.where(a <= 3.0, torch.full_like(a, 5, dtype=torch.int32), torch.where(a <= 4.0, torch.full_like(a, 6, dtype=torch.int32), torch.full_like(a, 7, dtype=torch.int32)))))
    return (m | (torch.signbit(q).to(torch.int32) << 3))
def quant_fp4_dev(x, tab):
    """ds4slot.quant_fp4_rows on a float32 device tensor [n, 512]; tab = the E4M3 positive table (float64, device). Returns uint8 [n, 288]."""
    n, d = x.shape; g = x.reshape(n, d // 16, 16)
    a = g.abs().amax(dim=2)
    s = _e4m3_round_dev((torch.clamp(a, min=float(np.float32(6.0 * 0.001953125))) / torch.tensor(6.0, dtype=torch.float32, device=x.device)).to(torch.float64))
    s32 = s.to(torch.float32)
    q = _e2m1_round_dev(torch.clamp(g / s32[..., None], -6.0, 6.0))
    codes = _e2m1_code_dev(q).reshape(n, d)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    # E4M3 code of each scale (ds4slot.e4m3_encode): nearest table entry, which must be exact
    aa = s.abs(); idx = torch.clamp(torch.searchsorted(tab, aa), 0, len(tab) - 1)
    if not bool(torch.all(tab[idx] == aa)): raise ValueError("quant_fp4_dev: a scale is not an E4M3 value")
    scales = (idx.to(torch.uint8) | (torch.signbit(s).to(torch.uint8) << 7))
    return torch.cat([packed, scales], dim=1)

def make_hybrid(prefix_text, qwen_session, head_slot, out_bin, prefix_ids, tail=256, cache=None, write=True, safety=0, device=None, trace=None):
    """cache: a dict kept between calls - the rows already mapped are not mapped again, so the conversion can run live while Qwen writes and the hand-off only maps the newest rows.  write=False: map and cache only.  safety: rows within this many tokens of the end are not cached (the end of the text can still change).
    device: None = the original CPU numpy arithmetic; or a torch device name ("cpu", "cuda", "auto") for the numeric stages.
    trace: optional dict; filled with the intermediate tensors per stage (F, X, Y per source layer, fp4 bytes per layer).
    stats["secs"]: wall time per stage."""
    cache = cache if cache is not None else {}
    secs = {}; t_ = [time.perf_counter()]
    def tick(name):
        now = time.perf_counter(); secs[name] = round(secs.get(name, 0.0) + now - t_[0], 4); t_[0] = now
    t = prefix_text.encode(); key = t[:300]
    q = strsess.read_session(qwen_session, verify=False); qids = q["token_ids"].tolist(); qpz = QV.bytes_of(qids); qa = b"".join(qpz).find(key)
    tick("read_session")
    head_ids, ident = read_meta_tokens(head_slot[:-4] + ".meta"); ids = np.concatenate([head_ids, np.asarray(prefix_ids, np.int64)]); P = len(ids)
    dpz = DV.bytes_of(ids.tolist()); da = b"".join(dpz).find(key); H = len(head_ids)
    if qa < 0 or da < 0: raise ValueError("the prefix text was not found in a token stream (qwen %d, deepseek %d)" % (qa, da))
    a = np.array(align.align([e - da for e in align.ends(dpz)], [e - qa for e in align.ends(qpz)])); de = np.array(align.ends(dpz))
    lo = int(np.searchsorted(de, da, side="right")); hi = min(P, int(np.searchsorted(de, da + len(t), side="left")) + 1)
    P0 = ((P - 1 - tail) // 2) * 2
    if P0 <= H: raise ValueError("the prefix is too short for a hybrid (P0 %d <= head %d)" % (P0, H))
    tick("tokenize_align")
    # which rows each source layer still needs (not cached), and the Qwen positions their tokens map to
    plan = {}; need = set()
    for l, R in ((2, 2), (8, 2), (14, 2), (20, 1)):
        done = cache.setdefault(l, {}); rws = []
        for r in range(0, P0 // R):
            tt = list(range(r * R, (r + 1) * R))
            if tt[0] < lo or tt[-1] >= hi or r in done: continue
            if tt[-1] >= P0 - safety: continue
            rws.append(r); need.update(int(x) for x in a[tt])
        plan[l] = rws
    need = np.array(sorted(need), dtype=np.int64); where = {int(x): i for i, x in enumerate(need)}
    F = {}
    if device is None:
        for L in QSA:
            K = q["full_attention"][L]["K"]; V = q["full_attention"][L]["V"]
            if len(need): F[L] = np.concatenate([strsess.unrope_keys(K[need], need).reshape(len(need), -1), V[need].reshape(len(need), -1)], axis=1)
    else:
        dev = resolve_device(device)
        if len(need):
            c, s = strsess.rope_tables(need)                       # float64 angles -> float32 tables, as unrope_keys does
            c = torch.from_numpy(c).to(dev); s = torch.from_numpy(s).to(dev)
            for L in QSA:
                K = torch.from_numpy(np.ascontiguousarray(q["full_attention"][L]["K"][need])).to(dev)
                V = torch.from_numpy(np.ascontiguousarray(q["full_attention"][L]["V"][need])).to(dev)
                F[L] = torch.cat([unrope_dev(K, c, s).reshape(len(need), -1), V.reshape(len(need), -1)], dim=1)
    tick("unrope_inputs")
    if trace is not None: trace["F"] = {L: (F[L].cpu().numpy() if device is not None else F[L]) for L in F}
    for l in plan:
        R = 1 if l == 20 else 2; rws = plan[l]
        if not rws: continue
        if device is None:
            m, net = cached_map(MAPS[l])
            X = [np.concatenate([F[L][[where[int(x)] for x in a[list(range(r * R, (r + 1) * R))]]].mean(0) for L in QSA]) for r in rws]
            tick("qsa_gather_python")
            with torch.no_grad(): Y = (net((torch.from_numpy(np.array(X, np.float32)) - m["mx"]) / m["sx"]) * m["sy"] + m["my"]).numpy()
            Xa = np.array(X, np.float32)
        else:
            m, net = map_on(MAPS[l], dev)
            tt = np.asarray(rws, np.int64)[:, None] * R + np.arange(R)[None, :]
            ni = torch.from_numpy(np.searchsorted(need, a[tt])).to(dev)          # [rows, R] indices into `need`
            Xt = torch.cat([F[L][ni].mean(dim=1) for L in QSA], dim=1)          # [rows, 10 * 1024]
            tick("qsa_gather_mean")
            with torch.no_grad(): Yt = (net((Xt - m["mx"]) / m["sx"]) * m["sy"] + m["my"])
            Y = Yt.cpu().numpy(); Xa = Xt.cpu().numpy()
        tick("mlp")
        if trace is not None: trace.setdefault("X", {})[l] = Xa; trace.setdefault("Y", {})[l] = Y
        for r, y in zip(rws, Y): cache[l][r] = y
    if not write: return {"cached_rows": {l: len(cache[l]) for l in cache}, "P0": P0, "secs": secs}
    b = open(head_slot, "rb").read(); il, Ph, tok_off, layers, srcs, end_state = BH.parse(b)
    out = bytearray(b[:16 + il]); out += struct.pack("<Q", P0); out += ids[:P0].astype("<i4").tobytes()
    for ly in layers: out += struct.pack("<Q", BH.WIN * BH.FP8) + bytes(BH.WIN * BH.FP8) + struct.pack("<Q", ly["cn"]) + bytes(ly["cn"] * 8)
    stats = {"P": P, "P0": P0, "head": H, "text_lo": lo, "text_hi": hi, "mapped_rows": {}}
    tab = None
    if device is not None: tab = torch.from_numpy(ds4slot._e4m3_pos_table().copy()).to(resolve_device(device))
    for s in srcs:
        l = s["layer"]; R = s["R"]; rows = P0 // R; hr = Ph // R
        idx = [r for r in range(hr, rows) if r in cache.get(l, {})]
        if device is None:
            ckv = np.zeros((rows, 512), np.float32)
            if hr: ckv[:hr] = ds4slot.decode_fp4_rows(np.frombuffer(b[s["ckv"]:s["ckv"] + hr * FP4], dtype=np.uint8).reshape(hr, FP4))
            for r in idx: ckv[r] = cache[l][r]
            rowsb = bytearray(ds4slot.quant_fp4_rows(ckv).tobytes()); rowsb[:hr * FP4] = b[s["ckv"]:s["ckv"] + hr * FP4]     # the head's rows keep their NATIVE bytes
        else:
            # head rows are overwritten with their native bytes below, so only the mapped rows are quantised (rows are independent)
            ckv = np.zeros((rows - hr, 512), np.float32)
            for r in idx: ckv[r - hr] = cache[l][r]
            rowsb = bytearray(quant_fp4_dev(torch.from_numpy(ckv).to(resolve_device(device)), tab).cpu().numpy().tobytes()) if rows > hr else bytearray()
            rowsb = bytearray(b[s["ckv"]:s["ckv"] + hr * FP4]) + rowsb
        tick("fp4_quant_" + str(l))
        if trace is not None: trace.setdefault("fp4", {})[l] = bytes(rowsb)
        ikb = bytearray(rows * FP4P); ikb[:hr * FP4P] = b[s["ik"]:s["ik"] + hr * FP4P]
        out += struct.pack("<Q", rows) + bytes(rowsb) + bytes(ikb); stats["mapped_rows"][l] = len(idx); stats["rows"] = stats.get("rows", {}); stats["rows"][l] = rows
    out += struct.pack("<Q", 0) + b[-8:]
    open(out_bin, "wb").write(bytes(out))
    toks = ids[:P0].astype("<i4").tobytes(); meta = struct.pack("<QQ", BH.META_MAGIC, len(ident)) + ident + struct.pack("<QQ", len(out), P0) + toks + struct.pack("<Q", 0) + struct.pack("<Q", BH.META_MAGIC)
    open(out_bin[:-4] + ".meta", "wb").write(meta)
    tick("assemble_write"); stats["secs"] = secs
    return stats
