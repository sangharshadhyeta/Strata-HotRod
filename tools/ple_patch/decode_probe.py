"""Can the next token be read linearly from the 16 base rows the table holds for a position?  (the closed-form route needs it)"""
import numpy as np, collections, sys, zlib
P=(sys.argv[1] if len(sys.argv) > 1 else ".").rstrip("/") + "/"   # a folder with rows.f32, meta.txt and tokens.txt from ple_patch_tool dump
meta=[l.split() for l in open(P+"meta.txt")]
meta=[m for m in meta if len(m)==3]; n=len(meta); D=128
rows=np.memmap(P+"rows.f32",dtype=np.float32,mode="r",shape=(n,16,D))
toks=open(P+"tokens.txt").read().splitlines()
seg={l.split(":")[0]:list(map(int,l.split(":")[1].split(","))) for l in toks}
y=np.array([int(m[2]) for m in meta]); cur=np.array([seg[m[0]][int(m[1])] for m in meta])
key=[tuple(seg[m[0]][int(m[1])-2:int(m[1])+1]) for m in meta]
test=np.array([zlib.crc32(repr(k).encode())%5==0 for k in key])          # split by the 3-gram: no key is in both sets
K=300; freq=collections.Counter(y[~test]); top=[t for t,_ in freq.most_common(K)]; cls={t:i for i,t in enumerate(top)}
keep=np.array([t in cls for t in y]); tr=(~test)&keep; te=test&keep
print(f"{n} positions, {tr.sum()} train / {te.sum()} test inside the top-{K} next tokens ({keep.mean():.1%} of all); distinct 3-grams train {len(set(k for k,t in zip(key,tr) if t))}")
X=np.asarray(rows).reshape(n,16*D)
mu=X[tr].mean(0); sd=X[tr].std(0)+1e-6; Xs=(X-mu)/sd
Y=np.zeros((n,K),np.float32); Y[np.arange(n)[keep],[cls[t] for t in y[keep]]]=1
best=None
for lam in (1e1,1e2,1e3,1e4):
    A=Xs[tr].T@Xs[tr]+lam*np.eye(16*D,dtype=np.float32); W=np.linalg.solve(A,Xs[tr].T@Y[tr])
    S=Xs[te]@W; top1=(S.argmax(1)==Y[te].argmax(1)).mean(); top5=np.mean([Y[te][i].argmax() in np.argsort(-S[i])[:5] for i in range(len(S))])
    print(f"ridge lambda={lam:g}: held-out top1 {top1:.3f} top5 {top5:.3f}")
    if best is None or top1>best[0]: best=(top1,top5,lam)
# baselines on the same test positions
maj=freq.most_common(1)[0][0]; print(f"majority token: top1 {(y[te]==maj).mean():.3f}")
bi=collections.defaultdict(collections.Counter)
for c,t in zip(cur[tr],y[tr]): bi[c][t]+=1
hit1=hit5=seen=0
for c,t in zip(cur[te],y[te]):
    if c in bi: seen+=1; mc=[a for a,_ in bi[c].most_common(5)]; hit1+= mc[0]==t; hit5+= t in mc
print(f"current-token bigram lookup (test positions whose current token was seen: {seen/te.sum():.1%}): top1 {hit1/te.sum():.3f} top5 {hit5/te.sum():.3f}")
print("best ridge:",best)
