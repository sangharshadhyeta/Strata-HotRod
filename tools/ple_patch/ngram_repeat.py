#!/usr/bin/env python3
"""How much could an exact n-gram memory add across conversations?  (offline, CPU only, no GPU, no server)

Text = the user's and the assistant's own words from saved Claude transcripts (system-reminder spans removed, tool
output counted separately).  Sessions are split by time: the oldest 70% build the table, the newest 30% are the test.
Only positions whose n-gram is NEW inside its own session are scored, because inside a session the model already sees
the earlier text through attention.  Output is aggregate numbers only; no text is printed."""
import glob, json, os, sys, time
from array import array
STAGE = sys.argv[2]          # "tok": system python with tokenizers (no numpy); "count": venv python with numpy
if STAGE == "tok":
    from tokenizers import Tokenizer
else:
    import numpy as np

TOK = "/home/Projects/serving/qwen4-rco-pack/pack_hcbf16/tokenizer/tokenizer.json"
PER_FILE_TOK = 400_000
MAX_TOTAL_TOK = 40_000_000
OUT = sys.argv[1]
def load_pack_tokenizer():
    """The pack's tokenizer.json is Strata's own format (gpt2 BPE: vocab.json + merges.txt + the pre-split pattern)."""
    from tokenizers import models, pre_tokenizers, decoders, Regex
    d = os.path.dirname(TOK)
    meta = json.load(open(TOK))
    t = Tokenizer(models.BPE.from_file(d + "/vocab.json", d + "/merges.txt"))
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(meta["pre_pattern"]), behavior="isolated"),
                                               pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    return t
tk = load_pack_tokenizer() if STAGE == "tok" else None
DUMP = "/root/.claude/jobs/743230e4/tmp/ngram_tokens"


def strip_spans(s, a, b):
    out, i = [], 0
    while True:
        j = s.find(a, i)
        if j < 0:
            out.append(s[i:]); break
        out.append(s[i:j])
        k = s.find(b, j)
        if k < 0: break
        i = k + len(b)
    return "".join(out)


def clean(s):
    s = strip_spans(s, "<system-reminder", "</system-reminder")
    s = strip_spans(s, "<task-notification>", "</task-notification>")
    s = strip_spans(s, "<pasted_content", "</pasted_content")
    return s


def texts_of(path):
    conv, tool = [], []
    with open(path, "r", errors="replace") as f:
        for line in f:
            if '"type":"user"' not in line and '"type":"assistant"' not in line and '"type": "user"' not in line and '"type": "assistant"' not in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            m = d.get("message")
            if not isinstance(m, dict): continue
            c = m.get("content")
            if isinstance(c, str):
                conv.append(clean(c)); continue
            if not isinstance(c, list): continue
            for b in c:
                if not isinstance(b, dict): continue
                t = b.get("type")
                if t == "text":
                    conv.append(clean(b.get("text", "")))
                elif t == "tool_result":
                    x = b.get("content")
                    if isinstance(x, str): tool.append(x[:20000])
                    elif isinstance(x, list):
                        for y in x:
                            if isinstance(y, dict) and y.get("type") == "text": tool.append(y.get("text", "")[:20000])
    return "\n".join(conv), "\n".join(tool)


def encode(text):
    if not text.strip(): return array("i")
    return array("i", tk.encode(text[: PER_FILE_TOK * 6], add_special_tokens=False).ids[:PER_FILE_TOK])


if STAGE == "tok":
    SEG_CHARS = 240_000          # about 60k tokens: one conversation-sized chunk, in time order
    CAP_TOK = {"conv": 60_000_000, "tool": 30_000_000}
    files = glob.glob("/root/.claude/projects/*/*.jsonl")
    files.sort(key=os.path.getmtime)
    print("transcript files:", len(files), "total GB %.2f" % (sum(os.path.getsize(p) for p in files) / 1e9), flush=True)
    segs = {"conv": [], "tool": []}
    for n, p in enumerate(files):
        cur = {"conv": [], "tool": []}; size = {"conv": 0, "tool": 0}
        def flush(kind):
            if size[kind] >= 20_000: segs[kind].append("\n".join(cur[kind]))
            cur[kind] = []; size[kind] = 0
        with open(p, "r", errors="replace") as f:
            for line in f:
                if '"type":"user"' not in line and '"type":"assistant"' not in line:
                    continue
                try: d = json.loads(line)
                except Exception: continue
                m = d.get("message")
                if not isinstance(m, dict): continue
                c = m.get("content")
                parts = []
                if isinstance(c, str): parts.append(("conv", clean(c)))
                elif isinstance(c, list):
                    for bl in c:
                        if not isinstance(bl, dict): continue
                        t = bl.get("type")
                        if t == "text": parts.append(("conv", clean(bl.get("text", ""))))
                        elif t == "tool_result":
                            x = bl.get("content")
                            if isinstance(x, str): parts.append(("tool", x[:20000]))
                            elif isinstance(x, list):
                                for y in x:
                                    if isinstance(y, dict) and y.get("type") == "text": parts.append(("tool", y.get("text", "")[:20000]))
                for kind, txt in parts:
                    if not txt.strip(): continue
                    cur[kind].append(txt); size[kind] += len(txt)
                    if size[kind] >= SEG_CHARS: flush(kind)
        flush("conv"); flush("tool")
        print("file", n, os.path.basename(p)[:12], "segments", {k: len(v) for k, v in segs.items()}, flush=True)
    sess = {"conv": [], "tool": []}
    for kind in ("conv", "tool"):
        S = segs[kind]
        enc = []
        for i in range(0, len(S), 32):
            for e in tk.encode_batch(S[i:i + 32], add_special_tokens=False):
                enc.append(array("i", e.ids))
        total = sum(len(x) for x in enc)
        k = max(1, -(-total // CAP_TOK[kind]))
        sess[kind] = [x for j, x in enumerate(enc) if j % k == 0 and len(x) >= 2000]
        print(kind, "segments", len(enc), "tokens %.1fM" % (total / 1e6), "keep every", k, "->", len(sess[kind]), flush=True)
    os.makedirs(DUMP, exist_ok=True)
    for kind in sess:
        for i, ids in enumerate(sess[kind]):
            with open("%s/%s_%05d.i32" % (DUMP, kind, i), "wb") as f: ids.tofile(f)
    print("dumped", flush=True); sys.exit(0)
sess = {k: [np.fromfile(q, dtype=np.int32) for q in sorted(glob.glob("%s/%s_*.i32" % (DUMP, k)))] for k in ("conv", "tool")}
print("loaded sessions", {k: len(v) for k, v in sess.items()}, flush=True)

M1 = np.uint64(0x9E3779B97F4A7C15); M2 = np.uint64(0xC2B2AE3D27D4EB4F)


def keys_for(t, n):
    """hash of tokens[i-n+1..i] for i in [n-1, len-2]; returns (keys, next_tokens)."""
    L = len(t) - 1
    k = np.zeros(L - (n - 1), np.uint64)
    for s in range(n):
        k = (k * M1) ^ (t[s: s + L - (n - 1)].astype(np.uint64) + np.uint64(1)) * M2
        k ^= k >> np.uint64(29)
    return k, t[n: n + L - (n - 1)]


def build_table(train, n):
    ks, ns = [], []
    for t in train:
        k, nx = keys_for(t, n); ks.append(k); ns.append(nx)
    k = np.concatenate(ks); nx = np.concatenate(ns).astype(np.uint64)
    pair = (k * M1) ^ (nx + np.uint64(7)) * M2
    pair ^= pair >> np.uint64(31)
    upair, idx, pc = np.unique(pair, return_index=True, return_counts=True)
    pk, pn = k[idx], nx[idx].astype(np.int32)
    order = np.lexsort((-pc, pk))                       # by key, then biggest count first
    pk, pn, pc = pk[order], pn[order], pc[order]
    first = np.r_[True, pk[1:] != pk[:-1]]
    ukeys = pk[first]
    maj_next, maj_cnt = pn[first], pc[first]
    grp = np.cumsum(first) - 1
    tot_cnt = np.bincount(grp, weights=pc).astype(np.int64)
    return ukeys, maj_next, maj_cnt, tot_cnt


def score(test, n, table):
    ukeys, maj_next, maj_cnt, tot_cnt = table
    npos = 0; in_sess_repeat = 0; in_sess_right = 0
    found = []; right = []; cnt = []; share = []
    for t in test:
        k, nx = keys_for(t, n)
        _, first_idx = np.unique(k, return_index=True)
        novel = np.zeros(len(k), bool); novel[first_idx] = True
        # in-session repeat: key seen earlier in this session; right if previous occurrence had the same next token
        order = np.argsort(k, kind="stable"); ks = k[order]
        same_prev = np.r_[False, ks[1:] == ks[:-1]]
        prev_next = np.r_[-1, nx[order][:-1]]
        in_sess_repeat += int(same_prev.sum()); in_sess_right += int((same_prev & (prev_next == nx[order])).sum())
        npos += len(k)
        kn, nn = k[novel], nx[novel]
        pos = np.searchsorted(ukeys, kn)
        pos[pos >= len(ukeys)] = 0
        hit = ukeys[pos] == kn
        found.append(hit); cnt.append(np.where(hit, tot_cnt[pos], 0))
        mc = np.where(hit, maj_cnt[pos], 0)
        share.append(np.where(hit, mc / np.maximum(tot_cnt[pos], 1), 0.0))
        right.append(hit & (maj_next[pos] == nn))
    found = np.concatenate(found); right = np.concatenate(right); cnt = np.concatenate(cnt); share = np.concatenate(share)
    N = len(found)
    r = {"positions": npos, "new_in_session": N, "in_session_repeat_rate": in_sess_repeat / max(npos, 1),
         "in_session_repeat_next_agrees": in_sess_right / max(in_sess_repeat, 1),
         "seen_in_older_sessions": found.mean(), "next_right_if_seen": right.sum() / max(found.sum(), 1)}
    for name, g in (("count>=2 share>=0.8", (cnt >= 2) & (share >= 0.8)), ("count>=5 share>=0.9", (cnt >= 5) & (share >= 0.9)),
                    ("count>=20 share>=0.95", (cnt >= 20) & (share >= 0.95))):
        r[name] = {"covers": float(g.mean()), "right_when_used": float(right[g].mean()) if g.any() else 0.0,
                   "right_of_all_new_positions": float((right & g).sum() / N)}
    return r


res = {}
for kind in ("conv", "tool"):
    S = sess[kind]
    if len(S) < 10: continue
    cut = int(len(S) * 0.7)
    train, test = S[:cut], S[cut:]
    res[kind] = {"train_sessions": len(train), "test_sessions": len(test), "train_tokens": int(sum(map(len, train))),
                 "test_tokens": int(sum(map(len, test)))}
    for n in (2, 3):
        t0 = time.time()
        table = build_table(train, n)
        res[kind]["n=%d" % n] = score(test, n, table)
        res[kind]["n=%d" % n]["table_keys"] = int(len(table[0]))
        print(kind, "n=%d done %.0fs" % (n, time.time() - t0), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
