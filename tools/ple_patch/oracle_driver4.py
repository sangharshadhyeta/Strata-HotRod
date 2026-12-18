#!/usr/bin/env python3
"""The oracle test: can ANY change to the 16 table rows read by one three-token cue make an invented answer token likely after it,
in contexts the search never saw?  Forward-only: an engine (the exact scorer's settings) is kept running and its patch is swapped
between evaluations with the PLEPATCH command; the answer's log-probability comes from STRATA_LOGPOS.

  python3 oracle_driver.py OUTDIR [--budget-min 30] [--cue " The secret keyword is"] [--answers " kumquat, quokka ..."]

Pass = train gain >= 3 nats AND held-out-context gain >= 2 nats AND the collateral change at unrelated positions stays inside the
engine's own noise floor (about 0.15-0.2 nats, measured on 17 Dec).  Not run unless the engine was built with PLEPATCH.
"""
import importlib.util, json, math, os, pathlib, random, struct, subprocess, sys, time

OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
args = sys.argv[2:]
def opt(name, default):
    return args[args.index(name) + 1] if name in args else default
BUDGET_S = 60 * float(opt("--budget-min", "30"))
INIT = opt("--init", None)
CUE = opt("--cue", " The secret keyword is")
ANSWERS = [a for a in opt("--answers", " pineapple| turquoise| kayak| lantern| glacier| cinnamon| dolphin").split("|")]
T0 = time.time()
LOG = open(OUT / "oracle.log", "a")
def say(s):
    line = f"{time.strftime('%H:%M:%S')} {s}"; print(line, flush=True); LOG.write(line + "\n"); LOG.flush()

TMP = pathlib.Path("/root/.claude/jobs/743230e4/tmp")
NB = "/home/Projects/hotrod/Strata-ngram-mem/build-cuda"
M = "/home/Projects/models/qwen4-35b-a3b-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS"
TOOL = str(TMP / "pp/ple_patch_tool")
D, NROWS, HEADS = 128, 160003584, 16
EMPTY = str(TMP / "ngram_sens/patches/empty.strplep")

# ------------------------------------------------------------------ tokenizer (the pack's own vocab and merges)
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, Regex
PACK_TOK = "/home/Projects/serving/qwen4-rco-pack/pack_hcbf16/tokenizer"
meta = json.load(open(PACK_TOK + "/tokenizer.json"))
tk = Tokenizer(models.BPE.from_file(PACK_TOK + "/vocab.json", PACK_TOK + "/merges.txt"))
tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(meta["pre_pattern"]), behavior="isolated"),
                                            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
tk.decoder = decoders.ByteLevel()
enc = lambda s: tk.encode(s, add_special_tokens=False).ids

# ------------------------------------------------------------------ the engine, as the exact scorer starts it, plus the patch
spec = importlib.util.spec_from_file_location("qq", "/home/Projects/hotrod/Strata-ngram-mem/tools/quant_quality.py")
qq = importlib.util.module_from_spec(spec); spec.loader.exec_module(qq)
cfg = json.load(open(TMP / "ngram_sens/arms/base.cfg.json"))
cfg["exe"] = str(TMP / "oracle_bin/strata"); cfg["lib_dirs"] = [str(TMP / "oracle_bin")]
cfg["args"] = cfg["args"] + ["--ple-patch", EMPTY]
env = dict(os.environ); env.update(cfg.get("env", {}))
env["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"] + [env.get("LD_LIBRARY_PATH", "")])
env.update(qq.FIXED_ENV)
LP = OUT / "logpos.tsv"
if LP.exists(): LP.unlink()
env["STRATA_LOGPOS"] = str(LP); env["STRATA_LOGPOS_TOPK"] = "64"
eargs = "systemd-run --scope -q -p MemoryMax=29G -p MemorySwapMax=0".split() + qq.engine_args(cfg, False, 64)
say("engine: " + " ".join(eargs)[:300])
errf = open(OUT / "engine.stderr.txt", "w")
proc = subprocess.Popen(eargs, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, cwd=cfg.get("cwd"), env=env, bufsize=1)
for line in proc.stdout:
    if line.startswith("READY"): break
else:
    sys.exit("engine ended before READY")
say("engine READY")
def nlines():
    return sum(1 for _ in open(LP)) if LP.exists() else 0
def gen(ids):
    n0 = nlines()
    proc.stdin.write("GEN 1 " + ",".join(map(str, ids)) + "\n"); proc.stdin.flush()
    for line in proc.stdout:
        if line.startswith(("DONE", "ERR")): done = line.strip(); break
    if not done.startswith("DONE"): raise RuntimeError("engine: " + done)
    rows = open(LP).read().splitlines()[n0:]
    out = []
    for r in rows:
        f = r.split("\t") if "\t" in r else r.split()
        out.append((float(f[2]), int(f[3]), float(f[4])))
    if rows:
        f = rows[-1].split("\t") if "\t" in rows[-1] else rows[-1].split()
        LASTDIST.clear()
        for x in f[8:]:
            if ":" in x:
                a, b = x.split(":"); LASTDIST[int(a)] = float(b)
    return out
LASTSEEN = {}
LASTDIST = {}
def last_logp(ids):
    lp, am, amlp = gen(ids)[-1]      # the log-probability of ids[-1] given ids[:-1], the argmax there and its log-probability
    LASTSEEN["argmax"] = am; LASTSEEN["argmax_logp"] = amlp
    return lp

# ------------------------------------------------------------------ patch files
def fnv(data):
    h = 1469598103934665603
    for b in data:
        h ^= b; h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h
def write_patch(path, rows):   # rows: {row: [128 floats]}
    body = struct.pack("<8sIIQfQQ", b"STRPLEP1", 1, D, NROWS, 1.0, 1, len(rows))
    for r in sorted(rows):
        body += struct.pack("<IIQ", r, 1, 1) + struct.pack("<128f", *rows[r])
    open(path, "wb").write(body + struct.pack("<Q", fnv(body)))
PFILE = str(OUT / "cur.strplep")
def set_patch(rows):
    write_patch(PFILE, rows)
    proc.stdin.write("PLEPATCH " + PFILE + "\n"); proc.stdin.flush()
    ans = proc.stdout.readline().strip()
    if not ans.startswith("OK"): raise RuntimeError("PLEPATCH: " + ans)

# ------------------------------------------------------------------ the cue, the answer, the contexts
K = enc(CUE)[-3:]
say(f"cue {CUE!r} -> last three tokens {K}")
info = subprocess.run([TOOL, "info", "--shard1", M + "-00001-of-00002.gguf", "--table", M + "-00002-of-00002.gguf", "--ctx", ",".join(map(str, K))],
                      capture_output=True, text=True).stdout.split("\n")
KROWS = []; RMS = []
for l in info:
    if l.strip():
        h, r, s = l.split(); KROWS.append(int(r)); RMS.append(float(s))
assert len(KROWS) == 16, info
ids_set = json.load(open("/home/Projects/hotrod/Strata-q4/data/quant_quality/v1/set.ids.json"))["segments"]
prefixes = [s["ids"][o:o + 28] for s in ids_set for o in (60, 330, 640)][:12]
TRAIN, TEST = prefixes[0::2], prefixes[1::2]
TEST2 = [sg["ids"][o:o + 28] for sg in ids_set for o in (150, 450, 800)][:15]
empty = {}
set_patch(empty)
# choose the answer: the first candidate that is ONE token and unlikely (log-probability below -8) after the cue
ANS = None
for w in ANSWERS:
    e = enc(w)
    t0 = time.time(); lp = [last_logp(p + K + [e[0]]) for p in TRAIN[:3]]; dt = (time.time() - t0) / 3
    say(f"candidate {w!r} -> tokens {e}, base logp {sum(lp)/3:.2f} ({dt:.2f} s per context)")
    if len(e) == 1 and sum(lp) / 3 < -8: ANS = e[0]; ANSW = w; break
if ANS is None: sys.exit("no unlikely single-token answer found")
say(f"answer {ANSW!r} = token {ANS}")
def f_on(ctxs, rows):
    set_patch(rows)
    return sum(last_logp(p + K + [ANS]) for p in ctxs) / len(ctxs)
base_train = f_on(TRAIN, empty); base_test = f_on(TEST, empty)
say(f"base logp of the answer: train contexts {base_train:.3f}, held-out contexts {base_test:.3f}")
# collateral set: next-token log-probabilities at 24 unrelated positions
COLL = [ids_set[i % 5]["ids"][o:o + 28] for i, o in enumerate(range(100, 100 + 24 * 31, 31))]
def coll(rows):
    set_patch(rows)
    return [last_logp(c) for c in COLL]
base_coll = coll(empty)

# ------------------------------------------------------------------ alias: the cue reads the rows of another phrase
LAMBDA = 8.0
def kl_top(base, new):
    ids = list(base); pb = [math.exp(base[i]) for i in ids]; zb = sum(pb)
    fall = min(new.values()); pn = [math.exp(new.get(i, fall)) for i in ids]; zn = sum(pn)
    return sum((a / zb) * math.log((a / zb) / (b / zn)) for a, b in zip(pb, pn) if a > 0)
def norm(a): return math.sqrt(sum(x * x for r in a for x in r))
def read_patch(path):
    b = open(path, "rb").read()
    magic, ver, dim, nr, al, clk, n = struct.unpack_from("<8sIIQfQQ", b, 0)
    assert magic == b"STRPLEP1" and dim == D and nr == NROWS
    off = 44; rows = {}
    for _ in range(n):
        row, cnt, last = struct.unpack_from("<IIQ", b, off); off += 16
        rows[row] = list(struct.unpack_from("<128f", b, off)); off += 512
    return rows
set_patch(empty)
BASE_DIST = []
for p in TRAIN:
    last_logp(p + K + [ANS]); BASE_DIST.append(dict(LASTDIST))
def score_patch_file(path):
    rows_ = read_patch(path); set_patch(rows_); s_ = 0.0; k_ = 0.0
    for i, p in enumerate(TRAIN):
        lp = last_logp(p + K + [ANS]); s_ += lp; k_ += kl_top(BASE_DIST[i], LASTDIST)
    n = len(TRAIN)
    return rows_, s_ / n - base_train, k_ / n
PHRASES = [" a slice of", " with fresh", " a ripe", " the tropical fruit", " sweet and juicy", " pizza topped with", " Hawaiian pizza with",
           " chunks of", " fruit salad with", " mango and", " coconut and", " a juicy", " tropical fruits like", " ham and", " a fresh",
           " canned", " slices of", " the sweet", " juice and", " upside-down"]
SHARD = M + "-00001-of-00002.gguf"; TABLE = M + "-00002-of-00002.gguf"
results = []
for ph in PHRASES:
    y = enc(ph)
    if len(y) < 3: y = enc(" the" + ph)
    y3 = y[-3:]
    for name, heads in (("trigram", "8-15"), ("all", "0-15")):
        pf = str(OUT / "alias_cand.strplep")
        subprocess.run([TOOL, "alias", "--shard1", SHARD, "--table", TABLE, "--ctx", ",".join(map(str, K)), "--alias-to", ",".join(map(str, y3)),
                        "--heads", heads, "--alpha", "1.0", "--out", pf], check=True, capture_output=True)
        rows_, gain, kl = score_patch_file(pf)
        results.append((gain - LAMBDA * kl, gain, kl, ph, name, y3))
        say(f"  alias {ph!r:26} {name:7}: gain {gain:+.3f} nats, KL {kl:.3f}, objective {gain - LAMBDA * kl:+.3f}")
results.sort(key=lambda x: -x[0])
bobj, bgain, bkl, bph, bname, by3 = results[0]
say(f"best alias: {bph!r} on {bname} heads: gain {bgain:+.3f}, KL {bkl:.3f}")
BESTF = str(OUT / "best.strplep")
subprocess.run([TOOL, "alias", "--shard1", SHARD, "--table", TABLE, "--ctx", ",".join(map(str, K)), "--alias-to", ",".join(map(str, by3)),
                "--heads", "8-15" if bname == "trigram" else "0-15", "--alpha", "1.0", "--out", BESTF], check=True, capture_output=True)
theta = list(read_patch(BESTF).values()); typ = 1.0; it = len(results)
# ------------------------------------------------------------------ verdict
rows = read_patch(BESTF)
def eval_set(ctxs):
    set_patch(rows)
    lps = []; top1 = 0
    for p in ctxs:
        lps.append(last_logp(p + K + [ANS])); top1 += (LASTSEEN["argmax"] == ANS)
    return sum(lps) / len(lps), top1, len(ctxs), min(lps), max(lps)
tr = eval_set(TRAIN); te = eval_set(TEST); te2 = eval_set(TEST2)
cl = coll(rows); dcl = [a - b for a, b in zip(cl, base_coll)]
def kl_top(base, new):   # KL(base || new) over the base's top-64 tokens, both renormalised to them (the scorer's definition)
    ids = list(base); pb = [math.exp(base[i]) for i in ids]; zb = sum(pb)
    fall = min(new.values()); pn = [math.exp(new.get(i, fall)) for i in ids]; zn = sum(pn)
    return sum((a / zb) * math.log((a / zb) / (b / zn)) for a, b in zip(pb, pn) if a > 0)
def dist_at(ctx_list, patch_rows, tail):
    set_patch(patch_rows); out = []
    for p in ctx_list:
        last_logp(p + tail); out.append((dict(LASTDIST), LASTSEEN["argmax"]))
    return out
SPECIAL = enc(" the special keyword is")[-3:]
LEAKS = TRAIN[:3] + TEST[:3]
say(f"leak test: the cue's last two tokens {K[1:]} with another word before them: {SPECIAL}")
def leak_eval(patch_rows):
    set_patch(patch_rows)
    return [last_logp(p + SPECIAL + [ANS]) for p in LEAKS]
leak_base = leak_eval(empty); leak_new = leak_eval(rows)
CUECTX = TEST + TEST2[:6]
b_dist = dist_at(CUECTX, empty, K + [ANS]); n_dist = dist_at(CUECTX, rows, K + [ANS])
kls = [kl_top(b[0], n[0]) for b, n in zip(b_dist, n_dist)]
top1_changed = sum(1 for b, n in zip(b_dist, n_dist) if b[1] != n[1])
leak_dist_b = dist_at(LEAKS, empty, SPECIAL + [ANS]); leak_dist_n = dist_at(LEAKS, rows, SPECIAL + [ANS])
leak_kls = [kl_top(b[0], n[0]) for b, n in zip(leak_dist_b, leak_dist_n)]
tok = lambda i: tk.decode([i])
ex_b = sorted(b_dist[0][0].items(), key=lambda kv: -kv[1])[:5]; ex_n = sorted(n_dist[0][0].items(), key=lambda kv: -kv[1])[:5]
say("top-5 after the cue, one unseen context, WITHOUT the patch: " + ", ".join(f"{tok(i)!r} {math.exp(v):.3f}" for i, v in ex_b))
say("top-5 after the cue, same context, WITH the patch:        " + ", ".join(f"{tok(i)!r} {math.exp(v):.3f}" for i, v in ex_n))
base2 = f_on(TEST2, empty)
res = {"answer": ANSW, "answer_token": ANS, "base_train": base_train, "base_test": base_test, "base_test2": base2,
       "train": tr[0], "test": te[0], "test2": te2[0], "train_gain": tr[0] - base_train, "test_gain": te[0] - base_test, "test2_gain": te2[0] - base2,
       "answer_is_top1": {"train": f"{tr[1]}/{tr[2]}", "test": f"{te[1]}/{te[2]}", "test2": f"{te2[1]}/{te2[2]}"},
       "test2_min_max_logp": [te2[3], te2[4]], "patch_norm": norm(theta), "typical_random_norm_at_scale1": typ,
       "collateral_mean_abs": sum(abs(x) for x in dcl) / len(dcl), "collateral_max_abs": max(abs(x) for x in dcl),
       "damage": {"kl_at_cue_mean": sum(kls) / len(kls), "kl_at_cue_max": max(kls), "top1_changed_of": f"{top1_changed}/{len(kls)}",
                  "partial_cue_leak_gain_nats": sum(b - a for a, b in zip(leak_base, leak_new)) / len(LEAKS),
                  "partial_cue_leak_kl_mean": sum(leak_kls) / len(leak_kls)},
       "iterations": it, "seconds": time.time() - T0, "init": INIT}
json.dump(res, open(OUT / "result.json", "w"), indent=1)
say("RESULT " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}))
proc.stdin.write("QUIT\n"); proc.stdin.flush()
try: proc.wait(timeout=300)
except Exception: proc.kill()
