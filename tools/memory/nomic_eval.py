#!/usr/bin/env python3
"""BM25 (serve/memory.py) against the nomic-embed-text-v1.5 embeddings (a llama-server --embedding on port 8791) on passages of our own docs.
Targets: docs/TOKEN-HISTORY.md, PLE-PATCH.md, MEMORY.md; the other docs are distractors.  Each query is worded differently from its answer."""
import json, math, os, shutil, sys, tempfile, time, urllib.request
import numpy as np
R = "/home/Projects/hotrod/Strata-ngram-mem"; sys.path.insert(0, R)
from serve.memory import MemoryStore, split_passages
URL = "http://127.0.0.1:8791/v1/embeddings"
def emb(texts, prefix, bs=16):
    out = []
    for i in range(0, len(texts), bs):
        body = json.dumps({"input": [prefix + t for t in texts[i:i + bs]], "model": "nomic"}).encode()
        j = json.load(urllib.request.urlopen(urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"}), timeout=300))
        out += [d["embedding"] for d in j["data"]]
    return np.array(out, dtype=np.float32)
def norm(m): return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
targets = ["docs/TOKEN-HISTORY.md", "docs/PLE-PATCH.md", "docs/MEMORY.md"]
distract = ["README.md", "docs/HOW_IT_WORKS.md", "docs/LORA-design.md", "docs/MODELS.md", "docs/DETAILS.md", "docs/DESIGN-living-model.md", "docs/FEATURES-qwen.md"]
passages, source = [], []
for f in targets + distract:
    p = os.path.join(R, f)
    if not os.path.exists(p): continue
    text = open(p, encoding="utf-8", errors="replace").read()[:120000]
    for ps in split_passages(text, 600):
        if len(ps.strip()) >= 20: passages.append(ps); source.append(f)
print(f"corpus: {len(passages)} passages from {len(set(source))} docs")
# (query, marker that identifies the answer passage)
Q = [("How many bytes does each token cost on disk in the history file?", "4 bytes a token"),
     ("Why can't I keep only the tokens for an old session and drop the saved state?", "do NOT make an old session reusable"),
     ("What does the loader do if the last record was only partly written?", "drops a damaged last record"),
     ("Does keeping past text change what the model says by itself?", "does not by itself change what the model writes"),
     ("What was the speed of a repeated prompt with the history switched on?", "104.0 -> 100.4"),
     ("When the patch has nothing in it, is the result different from not using it?", "byte-identical to no flag"),
     ("Why did the strong effect leak to near-matching text?", "bigram rows carry the effect"),
     ("What piece is still missing before patches can be written automatically?", "The **writer**"),
     ("How many rows does the Qwen4 phrase table have?", "160,003,584"),
     ("Did borrowing another phrase's stored values help?", "ple_patch_tool alias"),
     ("Where do the retrieved earlier notes get inserted, and for what reason?", "FIRST USER message"),
     ("How does the server know two requests belong to the same chat?", "a hash of its first user message"),
     ("What is done when the memory log grows too large?", "dropping the oldest half"),
     ("How can one request opt out of the memory?", '"strata_memory": false'),
     ("What did the nginx staging test demonstrate?", "orion-stage"),
     ("What are the weaknesses of matching on words?", "no stemming")]
gold = []
for q, mk in Q:
    g = {i for i, p in enumerate(passages) if mk in p and source[i] in targets}
    gold.append(g)
    if not g: print("  (no passage has the marker for:", q[:50], "|", mk, ")")
d = tempfile.mkdtemp(); st = MemoryStore(d, max_file_bytes=10**9, max_turn_chars=10**6, passage_chars=10**6)
for i, p in enumerate(passages): st.add_turn(f"c{i}", "assistant", p)
text2idx = {}
for i, p in enumerate(passages): text2idx.setdefault(p.strip(), i)
def bm25_scores(q):
    qt = set(__import__("serve.memory", fromlist=["tokenize"]).tokenize(q))
    sc = st._score(qt) if qt else {}
    # st passages are in insertion order = corpus order (one passage per turn)
    v = np.zeros(len(passages), dtype=np.float32)
    for idx, s in sc.items(): v[idx] = s
    return v
CACHE = "/root/.claude/jobs/743230e4/tmp/nomic_docs.npy"
t0 = time.time()
if os.path.exists(CACHE) and np.load(CACHE).shape[0] == len(passages): D = np.load(CACHE)
else:
    D = norm(emb(passages, "search_document: ")); np.save(CACHE, D)
t_docs = time.time() - t0
t0 = time.time(); QE = norm(emb([q for q, _ in Q], "search_query: ")); t_q = time.time() - t0
print(f"embedded {len(passages)} passages in {t_docs:.1f} s ({len(passages)/t_docs:.0f}/s on the CPU), {len(Q)} queries in {t_q*1000:.0f} ms ({t_q/len(Q)*1000:.0f} ms each)")
D256 = norm(D[:, :256]); Q256 = norm(QE[:, :256])
def evaluate(name, scorer):
    r1 = r3 = r5 = 0; mrr = 0.0; miss = []
    for qi, (q, mk) in enumerate(Q):
        s = scorer(qi); order = np.argsort(-s)
        rank = next((k for k, i in enumerate(order) if i in gold[qi]), 10**6)
        r1 += rank < 1; r3 += rank < 3; r5 += rank < 5; mrr += 1 / (rank + 1) if rank < 10**6 else 0
        if rank >= 3: miss.append((q[:56], rank + 1 if rank < 10**6 else None))
    n = len(Q); print(f"  {name:34} recall@1 {r1}/{n}  @3 {r3}/{n}  @5 {r5}/{n}  MRR {mrr/n:.3f}" + (f"   misses(@3): {miss}" if miss and len(miss) <= 4 else ""))
bm = [bm25_scores(q) for q, _ in Q]
cos = lambda qi: D @ QE[qi]; cos256 = lambda qi: D256 @ Q256[qi]
def hybrid(w):
    def f(qi):
        b = bm[qi] / (bm[qi].max() or 1.0); c = cos(qi); c = (c - c.min()) / ((c.max() - c.min()) or 1.0)
        return w * b + (1 - w) * c
    return f
def rrf(qi):
    rb = np.empty(len(passages)); rb[np.argsort(-bm[qi])] = np.arange(len(passages)); rc = np.empty(len(passages)); rc[np.argsort(-cos(qi))] = np.arange(len(passages))
    return 1 / (60 + rb) + 1 / (60 + rc)
print("results:")
evaluate("BM25 (what is live now)", lambda qi: bm[qi])
evaluate("nomic 768-d cosine", cos)
evaluate("nomic 256-d cosine (smaller)", cos256)
evaluate("hybrid 0.3 BM25 + 0.7 nomic", hybrid(0.3))
evaluate("hybrid 0.5 / 0.5", hybrid(0.5))
evaluate("reciprocal-rank fusion", rrf)
def rank_of(scorer, qi):
    order = np.argsort(-scorer(qi)); return next((k + 1 for k, i in enumerate(order) if i in gold[qi]), None)
print(f"  per query (rank of the answer passage; - = none):  {'query':58} BM25  nomic  blend")
for qi, (q, mk) in enumerate(Q):
    print(f"  {qi+1:2}  {q[:58]:58} {str(rank_of(lambda i: bm[i], qi) or '-'):>4} {str(rank_of(cos, qi) or '-'):>6} {str(rank_of(hybrid(0.5), qi) or '-'):>6}")
shutil.rmtree(d, ignore_errors=True)
