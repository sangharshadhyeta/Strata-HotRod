import json, re
D = '/root/.claude/jobs/743230e4/tmp/qrun'
arms = {}
for a in ('plain', 'old', 'new'):
    try: arms[a] = json.load(open(f'{D}/{a}.json'))
    except Exception: pass
def stat(v, k):
    r = [v[i] for i in k]
    loops = sum(x.get('finish') == 'length' for x in r)
    early = sum(x.get('finish') == 'stop' and not x['got'] for x in r)
    return (f"{sum(x['ok'] for x in r)}/{len(k)} right | no-answer {sum(not x['got'] for x in r)} "
            f"(early stops {early}) | {sum(x['tokens'] for x in r)/max(1,len(k)):.0f} tok/q "
            f"| {sum(x['tok_s'] for x in r)/max(1,len(k)):.1f} tok/s | loops {loops}")
if 'old' in arms and 'new' in arms:
    k75 = sorted(set(arms['old']) & set(arms['new']), key=int)
    print(f"75-intersection (old&new have {len(k75)}):")
    for a, v in arms.items():
        kk = [i for i in k75 if i in v]
        print(f"  {a:5s} on {len(kk)}: {stat(v, kk)}")
for a, v in arms.items():
    k = sorted(v, key=int)
    print(f"FULL {a}: {len(k)} questions | {stat(v, k)}")
if 'old' in arms and 'new' in arms:
    k = sorted(set(arms['old']) & set(arms['new']), key=int)
    print(f"only old right: {sum(arms['old'][i]['ok'] and not arms['new'][i]['ok'] for i in k)} | only new right: {sum(arms['new'][i]['ok'] and not arms['old'][i]['ok'] for i in k)}")
if 'plain' in arms and 'old' in arms:
    k = sorted(set(arms['plain']) & set(arms['old']), key=int)
    print(f"only plain right: {sum(arms['plain'][i]['ok'] and not arms['old'][i]['ok'] for i in k)} | only old right: {sum(arms['old'][i]['ok'] and not arms['plain'][i]['ok'] for i in k)}")
if 'plain' in arms and 'new' in arms:
    k = sorted(set(arms['plain']) & set(arms['new']), key=int)
    print(f"only plain right: {sum(arms['plain'][i]['ok'] and not arms['new'][i]['ok'] for i in k)} | only new right: {sum(arms['new'][i]['ok'] and not arms['plain'][i]['ok'] for i in k)}")