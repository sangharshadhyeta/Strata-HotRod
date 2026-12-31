import json, sys, glob, numpy as np
sys.path.insert(0, '/home/Projects/qdh-m2m'); sys.path.insert(0, '/home/Projects/hotrod/Strata-living-model/tools/qdh')
import align
D = '/home/Projects/serving/qwen4-heretic-pack/pack/tokenizer/'
V = {i: t for t, i in json.load(open(D + 'vocab.json')).items()}
for t, i in json.load(open(D + 'tokenizer.json')).get('added_tokens', []) and [(a['content'], a['id']) for a in json.load(open(D + 'tokenizer.json'))['added_tokens']]: V[i] = t
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for x in range(256):
    if x not in bs: bs.append(x); cs.append(256 + n); n += 1
B = {chr(c): x for x, c in zip(bs, cs)}
class tk:
    @staticmethod
    def decode(ids, **kw): return b''.join(bytes(B[c] for c in V[i]) if all(c in B for c in V.get(i, '?')) else V.get(i, f'<{i}>').encode() for i in ids).decode('utf-8', 'replace')
segs = {s['name']: s['ids'] for s in json.load(open('../nextword/segs.json'))}
for n in [k for k in segs if k.startswith('normal')][:2] + [k for k in segs if k.startswith('loop')][:1]:
    ids = segs[n]; print('=====', n, len(ids)); print(repr(tk.decode(ids[:220], skip_special_tokens=False))); print('... later:', repr(tk.decode(ids[900:1100], skip_special_tokens=False)))
r = align.read_rtr2('/mnt/nvme/qdh_hetero/host_trace2.rtr2', 2048)[14]
q = int([k for k in segs if k.startswith('normal')][0][6:]); m = r['req'] == q; pos, tok = r['pos'][m], r['tok'][m]
u, c = np.unique(pos, return_counts=True)
dis = sum(len(set(tok[pos == p].tolist())) > 1 for p in u[c > 1][:3000])
print(f'request {q}: {len(pos)} rows, {len(u)} positions, {int((c > 1).sum())} positions recorded more than once, {dis} of them with DIFFERENT tokens; position gaps: {int((np.diff(u) != 1).sum())}')
