import sys, types, json, numpy as np
sys.modules['yaml']=types.ModuleType('yaml'); sys.path.insert(0,'/home/Projects/hotrod/Strata-living-model/tools/qdh'); import align
B='/mnt/nvme/qdh_hetero'; N='/root/.claude/jobs/743230e4/tmp/nw'
sp=json.load(open(B+'/align_loop/report.json'))['splits']; sp=sp.get('splits',sp)
def reqs(path):
    r=align.read_rtr2(path,2048)[14]; out={}
    for q in np.unique(r['req']):
        m=r['req']==q; pos=r['pos'][m]; tok=r['tok'][m]; u,i=np.unique(pos,return_index=True)
        out[int(q)]=(tok[i].tolist(), len(u), int(u[0]), int(u[-1]))
    return out
segs=[]
L=reqs(B+'/host_trace_loop_re.rtr2')
for q in sp['test']: ids=L[int(q)][0]; segs.append({'name':f'loop{int(q)}','ids':ids[:4000]})
H=reqs(B+'/host_trace2.rtr2'); total=0
for q,(ids,n,a,b) in H.items():
    if n<300 or total>=8000: continue
    segs.append({'name':f'normal{q}','ids':ids[:2000]}); total+=len(ids[:2000])
for s in segs: print(s['name'], len(s['ids']))
print('total', sum(len(s['ids']) for s in segs), '| normal trace requests', len(H))
json.dump(segs, open(N+'/segs.json','w'))
