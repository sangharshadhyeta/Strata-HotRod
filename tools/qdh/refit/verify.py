import json, sys, time, torch, numpy as np
import qtorch; from qtorch import *
DEV = sys.argv[2] if len(sys.argv) > 2 else 'cuda'; qtorch.DEVICE = DEV
N = '/root/.claude/jobs/743230e4/tmp/nw'
seg = next(s for s in json.load(open(N + '/segs.json')) if s['name'] == 'normal1')
r = next(r for r in json.load(open(N + '/A_off.seg.json'))['segments'] if r['name'] == 'normal1')
eng = {}
for l in open(N + '/A_off.logpos').read().split('\n')[r['first_line']:r['end_line']]:
    f = l.split('\t'); eng[int(f[0])] = (int(f[1]), float(f[2]), int(f[3]))
ids = seg['ids'][:int(sys.argv[1])]
for n in ('blk.0.hc_attn_norm.weight', 'blk.3.attn_q_norm.weight', 'blk.0.ssm_norm.weight', 'blk.3.indexer.q_norm.weight', 'blk.1.ple_norm_key.weight'):
    print(n, 'mean in file', round(float(W(n).mean()), 3))
h = forward(ids, device=DEV, log=True)
head = W('output.weight').to(DEV, torch.bfloat16)
with torch.no_grad(): lp = torch.log_softmax((h[0].to(torch.bfloat16) @ head.T).float(), -1)
pairs = [(float(lp[p, ids[p + 1]]), eng[p][1], int(lp[p].argmax()) == eng[p][2]) for p in range(len(ids) - 1) if p in eng and eng[p][0] == ids[p + 1]]
a, b = np.array([x[0] for x in pairs]), np.array([x[1] for x in pairs])
print(f'positions {len(pairs)} | mean loss torch {-a.mean():.4f} engine {-b.mean():.4f} | correlation {np.corrcoef(a, b)[0, 1]:.4f} | median gap {np.median(abs(a - b)):.3f} | same top word {100 * np.mean([x[2] for x in pairs]):.1f}%')
