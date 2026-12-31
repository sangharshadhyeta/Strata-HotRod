import json, os, random, re
N=os.path.dirname(os.path.abspath(__file__)); arms=['A_off','B_rule','C_forced','D_shuffled']
def load(a):
    if not os.path.exists(f'{N}/{a}.seg.json'): return None
    L=open(f'{N}/{a}.logpos').read().split('\n'); out={}
    for s in json.load(open(f'{N}/{a}.seg.json'))['segments']:
        rows=[l.split('\t') for l in L[s['first_line']:s['end_line']] if l]
        out[s['name']]={int(r[0]):(int(r[1]),-float(r[2]),int(r[5])) for r in rows}
    return out
D={a:load(a) for a in arms}; D={a:v for a,v in D.items() if v}
print('arms scored:', list(D))
for group in ('loop','normal'):
    keys=[(s,p) for s in D['A_off'] if s.startswith(group) for p in D['A_off'][s] if all(p in D[a].get(s,{}) for a in D)]
    if not keys: continue
    assert all(D[a][s][p][0]==D['A_off'][s][p][0] for a in D for s,p in keys), 'targets differ'
    print(f'== {group}: {len(keys)} words scored in {len(set(s for s,_ in keys))} texts')
    for a in D:
        loss=sum(D[a][s][p][1] for s,p in keys)/len(keys); top=sum(D[a][s][p][2] for s,p in keys)/len(keys)
        line=f'  {a:11s} loss {loss:.4f}  top-1 right {100*top:.2f}%'
        if a!='A_off':
            segs=sorted(set(s for s,_ in keys)); per={s:[D[a][s][p][1]-D['A_off'][s][p][1] for q,p in keys if q==s] for s in segs}
            d=sum(map(sum,per.values()))/len(keys); r=random.Random(0); bs=[]
            for _ in range(2000):   # resample whole texts: words inside one text are not independent
                pick=[r.choice(segs) for _ in segs]; bs.append(sum(sum(per[s]) for s in pick)/sum(len(per[s]) for s in pick))
            bs.sort(); moved=sum(abs(x)>1e-4 for v in per.values() for x in v)
            line+=f'  | vs off {d:+.4f} (95% {bs[50]:+.4f} to {bs[1949]:+.4f}), better in {sum(sum(v)<0 for v in per.values())}/{len(segs)} texts, {100*moved/len(keys):.0f}% of words changed'
        print(line)
for a in D:
    e=open(f'{N}/{a}.logpos.stderr.txt',errors='replace').read()
    for l in [l for l in e.split('\n') if re.search(r'qdh.*(rows|share|applied|picks|min|shuffled)',l)][-3:]: print(a, l[:230])
