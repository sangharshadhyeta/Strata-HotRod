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
    return [float((r.split("\t") if "\t" in r else r.split())[2]) for r in rows]
def last_logp(ids):
    return gen(ids)[-1]      # the log-probability of ids[-1] given ids[:-1]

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

# ------------------------------------------------------------------ search
rng = random.Random(7)
def sample(scale):
    return [[rng.gauss(0, 1) * RMS[h] * scale for _ in range(D)] for h in range(HEADS)]
def to_rows(theta):
    return {KROWS[h]: theta[h] for h in range(HEADS)}
def add(a, b, m=1.0): return [[x + m * y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]
def norm(a): return math.sqrt(sum(x * x for r in a for x in r))
zero = [[0.0] * D for _ in range(HEADS)]
best = (base_train, zero); hist = []
say("phase R: random directions")
for sc in (0.3, 1.0, 3.0):
    for _ in range(10):
        if time.time() - T0 > BUDGET_S * 0.4: break
        th = sample(sc); v = f_on(TRAIN, to_rows(th)); hist.append(("R", sc, v))
        if v > best[0]: best = (v, th)
    say(f"  scale {sc}: best so far {best[0]:.3f} (base {base_train:.3f}); evaluations {len(hist)}")
say("phase E: antithetic evolution strategy from the best random point")
theta = best[1]; cur = best[0]; sigma = 1.0
typ = norm(sample(1.0))
it = 0
while time.time() - T0 < BUDGET_S * 0.8:
    it += 1
    eps = [sample(sigma) for _ in range(6)]
    g = zero
    for e in eps:
        fp = f_on(TRAIN, to_rows(add(theta, e))); fm = f_on(TRAIN, to_rows(add(theta, e, -1.0)))
        g = add(g, e, (fp - fm) / 12.0)
    gn = norm(g)
    if gn == 0: sigma *= 0.7; continue
    cand = []
    for m in (0.5, 1.0, 2.0):
        th = add(theta, g, m * typ * sigma / gn); cand.append((f_on(TRAIN, to_rows(th)), th))
    fb, thb = max(cand, key=lambda x: x[0])
    if fb > cur: theta, cur = thb, fb
    else: sigma *= 0.7
    say(f"  iter {it}: train logp {cur:.3f} (base {base_train:.3f}), sigma {sigma:.2f}, patch norm {norm(theta):.2f}, {int(time.time()-T0)} s")
# ------------------------------------------------------------------ verdict
rows = to_rows(theta)
tr1 = f_on(TRAIN, rows); tr2 = f_on(TRAIN, rows)
te = f_on(TEST, rows)
cl = coll(rows)
dcl = [a - b for a, b in zip(cl, base_coll)]
res = {"cue": CUE, "key_tokens": K, "answer": ANSW, "answer_token": ANS, "evaluations": len(hist),
       "base_train": base_train, "base_test": base_test, "train": tr1, "train_repeat": tr2, "test": te,
       "train_gain": tr1 - base_train, "test_gain": te - base_test, "patch_norm": norm(theta),
       "typical_random_norm_at_scale1": typ, "collateral_mean_abs": sum(abs(x) for x in dcl) / len(dcl),
       "collateral_max_abs": max(abs(x) for x in dcl), "collateral_changes": dcl, "seconds": time.time() - T0,
       "random_phase_best": max([h[2] for h in hist] or [base_train]) - base_train}
res["pass"] = bool(res["train_gain"] >= 3 and res["test_gain"] >= 2 and res["collateral_mean_abs"] <= 0.3)
json.dump(res, open(OUT / "result.json", "w"), indent=1)
say("RESULT " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "collateral_changes"}))
proc.stdin.write("QUIT\n"); proc.stdin.flush()
try: proc.wait(timeout=300)
except Exception: proc.kill()
