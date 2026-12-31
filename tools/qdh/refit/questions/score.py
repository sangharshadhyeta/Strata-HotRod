import json
D = '/root/.claude/jobs/743230e4/tmp/qrun'
A, B = (json.load(open(f'{D}/{a}.json')) for a in ('old', 'new')); k = [i for i in A if i in B]
for n, v in (('old maps', A), ('new maps', B)):
    r = [v[i] for i in k]; print(f"SCORE {n}: {sum(x['ok'] for x in r)}/{len(k)} right | no answer {sum(not x['got'] for x in r)} | {sum(x['tokens'] for x in r) / max(1, len(k)):.0f} tokens per question | {sum(x['tok_s'] for x in r) / max(1, len(k)):.1f} tok/s")
print(f"SCORE only old right: {sum(A[i]['ok'] and not B[i]['ok'] for i in k)} | only new right: {sum(B[i]['ok'] and not A[i]['ok'] for i in k)}")
