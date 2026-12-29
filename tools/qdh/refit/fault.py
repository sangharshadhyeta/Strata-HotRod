import json, sys, math, torch
exec(open('/home/Projects/qdh-m2m/refit/decode.py').read().split("segs = {s['name']")[0])
import qtorch; from qtorch import *
qtorch.DEVICE = 'cpu'; torch.set_num_threads(6)
N = '/root/.claude/jobs/743230e4/tmp/nw'
ids = next(s for s in json.load(open(N + '/segs.json')) if s['name'] == 'loop2')['ids'][:512]
# the places where the engine's plain Qwen put end-of-text first although the text goes on
r = next(s for s in json.load(open(N + '/A_off.seg.json'))['segments'] if s['name'] == 'loop2')
rows = [l.split('\t') for l in open(N + '/A_off.logpos').read().split('\n')[r['first_line']:r['end_line']] if l]
bad = [int(x[0]) for x in rows if int(x[3]) == 248044 and int(x[1]) != 248044 and int(x[0]) < 511 and ids[int(x[0]) + 1] == int(x[1])]
h = forward(ids, device='cpu')
with torch.no_grad(): lp = torch.log_softmax(h[0].float() @ W('output.weight').T, -1)
tgt = torch.tensor(ids[1:]); got = lp[:-1]; loss = -got[torch.arange(511), tgt]; top = got.argmax(1)
print(f'RESULT {sys.argv[1]}: loss {loss.mean():.3f} | top word right {100 * (top == tgt).float().mean():.1f}% | end-of-text guessed mid-text on {int(((top == 248044) & (tgt != 248044)).sum())} of 511 words | at the {len(bad)} failing places: still end-of-text on {sum(int(top[p]) == 248044 for p in bad)}, true word right on {sum(int(top[p]) == ids[p + 1] for p in bad)}')
print('file', sys.argv[1], 'sample', [(tk.decode([ids[p + 1]]), tk.decode([int(top[p])])) for p in bad[:6]])
