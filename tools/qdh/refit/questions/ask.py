import json, re, sys, time, urllib.request
D = '/root/.claude/jobs/743230e4/tmp/qrun'; arm, block = sys.argv[1], int(sys.argv[2])
info = open('/home/Projects/serving/8095-control/lan_server.info').read()
try: key = json.loads(info)['api_key']
except Exception: key = next(l.replace('=', ' ').replace(':', ' ').split()[-1] for l in info.splitlines() if l.strip().startswith('api_key'))
ids = json.load(open('/home/Projects/qdh-m2m/refit/think_data.json'))['test_ids']
Q = {q['id']: q for q in json.load(open('/root/.claude/jobs/743230e4/tmp/evalq2/questions.json'))}
OUT = f'{D}/{arm}.json'
try: out = json.load(open(OUT))
except Exception: out = {}
if block < 0: ids = [int(x) for x in json.load(open(D + '/failed.json'))]
for n, i in enumerate(ids if block < 0 else ids[block * 25:(block + 1) * 25], 1 if block < 0 else block * 25 + 1):
    if str(i) in out: continue
    body = {'messages': [{'role': 'user', 'content': Q[i]['prompt']}], 'max_tokens': 20000, 'temperature': 0, 'stream': True}
    req = urllib.request.Request('http://127.0.0.1:8095/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    print(f'\n\033[1;36m=== {arm} maps | question {n}/{len(ids)} (id {i}) ===\033[0m', flush=True)
    t1 = None; fin = None; think = []; text = []
    for line in urllib.request.urlopen(req, timeout=1800):
        if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]': continue
        for c in json.loads(line[6:]).get('choices', []):
            r = c['delta'].get('reasoning_content'); a = c['delta'].get('content'); fin = c.get('finish_reason') or fin
            if (r or a) and t1 is None: t1 = time.time()
            if r: think.append(r); print('\033[2m' + r + '\033[0m', end='', flush=True)
            if a: text.append(a); print(a, end='', flush=True)
    time.sleep(0.5)
    g = None
    for l in open('/home/Projects/serving/8095-control/lan_server.log', errors='replace'):
        m = re.search(r'(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)', l); g = m or g
    ans = ''.join(text); got = (re.findall(r'(?i:answer)\s*:\s*\**\(?([A-J])\b', ans) or [''])[-1].upper()
    rec = {'answer': ans, 'thinking': ''.join(think), 'got': got, 'key': str(Q[i]['answer']).strip().upper(), 'finish': fin, 'tokens': int(g[1]) if g else 0, 'tok_s': float(g[3]) if g else 0.0}
    rec['ok'] = got == rec['key']; out[str(i)] = rec; json.dump(out, open(OUT, 'w'))
    v = list(out.values())
    print(f"\n\033[1;33m-- {arm}: got {got or 'no answer'}, key {rec['key']}, {'RIGHT' if rec['ok'] else 'WRONG'} | {rec['tokens']} tokens at {rec['tok_s']} tok/s | so far {sum(x['ok'] for x in v)}/{len(v)} right, mean {sum(x['tok_s'] for x in v) / len(v):.1f} tok/s\033[0m", flush=True)
