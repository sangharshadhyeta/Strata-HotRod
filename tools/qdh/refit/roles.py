import json, collections
exec(open('decode.py').read().split("segs = {s['name']")[0])
N='/root/.claude/jobs/743230e4/tmp/nw'; segs={s['name']:s['ids'] for s in json.load(open(N+'/segs.json'))}
start=next(i for i,t in V.items() if t=='<|im_start|>'); end=next(i for i,t in V.items() if t=='<|im_end|>')
for a in ('A_off','B_rule','C_forced','D_shuffled','E_new','F_newshuf','G_newrule'):
    L=open(f'{N}/{a}.logpos').read().split('\n'); c=collections.defaultdict(lambda:[0,0,0,0.0])
    for s in json.load(open(f'{N}/{a}.seg.json'))['segments']:
        ids=segs[s['name']]; role=[]; cur='?'
        for i,t in enumerate(ids):
            if t==start: cur=tk.decode(ids[i+1:i+2])
            role.append(cur)
        think=False; kind=[]
        for i,t in enumerate(ids):
            w=V.get(t,'')
            if w=='<think>': think=True
            kind.append(role[i]+(' thinking' if think and role[i]=='assistant' else ''))
            if w=='</think>': think=False
        for l in L[s['first_line']:s['end_line']]:
            if not l: continue
            f=l.split('\t'); p=int(f[0])
            if p+1>=len(ids): continue
            x=c[kind[p+1]]; x[0]+=1; x[1]+=int(f[3])==248044 and int(f[1])!=248044; x[2]+=int(f[5]); x[3]-=float(f[2])
    print(a)
    for k,(n,e,r,l) in sorted(c.items()): print(f'   {k!r:22s} words {n:5d} | end-of-text mid-text {100*e/n:5.1f}% | loss {l/n:.3f} | top right {100*r/n:.1f}%')
print('--- the "assistant, outside thinking" words')
L=open(f'{N}/A_off.logpos').read().split('\n'); shown=0; where=collections.Counter()
for s in json.load(open(f'{N}/A_off.seg.json'))['segments']:
    ids=segs[s['name']]; rows={int(l.split('\t')[0]):l.split('\t') for l in L[s['first_line']:s['end_line']] if l}
    for i,t in enumerate(ids):
        if t==start and tk.decode(ids[i+1:i+2])=='assistant':
            j=next((k for k in range(i+1,len(ids)) if ids[k]==end), len(ids)); span=ids[i:j]
            think_end=next((k for k in range(i,j) if V.get(ids[k])=='</think>'), None)
            where['turns']+=1; where['with </think>']+=think_end is not None
            if think_end is not None and j-think_end>3 and shown<3:
                shown+=1; print(s['name'],'reply after thinking:',repr(tk.decode(ids[think_end+1:think_end+30])))
                for p in range(think_end, min(j-1, think_end+14)):
                    f=rows[p]; print(f'    true {tk.decode([int(f[1])])!r:14s} Qwen guess {tk.decode([int(f[3])])!r}')
print(dict(where))
