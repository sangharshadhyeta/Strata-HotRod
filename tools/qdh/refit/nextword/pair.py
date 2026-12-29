exec(open('/root/.claude/jobs/743230e4/tmp/nw/score.py').read().split("D={a:load(a)")[0])
D={a:load(a) for a in arms}; import random
for group in ('loop','normal'):
    segs=[s for s in D['A_off'] if s.startswith(group)]
    for x,y in (('C_forced','D_shuffled'),('B_rule','D_shuffled')):
        per=[[D[x][s][p][1]-D[y][s][p][1] for p in D[x][s] if p in D[y][s]] for s in segs]
        r=random.Random(0); bs=sorted((lambda k: sum(map(sum,k))/sum(map(len,k)))([r.choice(per) for _ in per]) for _ in range(2000))
        print(f'{group}: {x} minus {y} = {sum(map(sum,per))/sum(map(len,per)):+.4f} (95% {bs[50]:+.4f} to {bs[1949]:+.4f}); positive means real DeepSeek is worse')
