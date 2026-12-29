# the reasoning text for the refit: replies with a correct answer (written by Qwen3.8 Flash Next, Oct), one per question
import json, sys, hashlib, random
sys.path.insert(0, '/home/Projects/hotrod/Strata-duo-serve/tools')
from strata_tokenizer import Tokenizer
D = '/home/Projects/serving/qwen4-heretic-pack/pack/tokenizer'; E2 = '/root/.claude/jobs/743230e4/tmp/evalq2'
from pathlib import Path
tpath = Path(D)
V = json.loads((tpath / 'vocab.json').read_text()); toks = [None] * len(V)
for t, i in V.items(): toks[i] = t
merges = [l for l in (tpath / 'merges.txt').read_text().split('\n') if l]
types = json.loads((tpath / 'token_type.json').read_text())
toks += [''] * (len(types) - len(toks))
tk = Tokenizer(toks, merges, types)
enc = lambda s: tk.encode(s, parse_special=True)
if __name__ == '__main__':
    import re
    Q = {q['id']: q for q in json.load(open(E2 + '/questions.json'))}
    final = lambda a: (re.findall(r'(?i:answer)\s*:\s*\**\(?([A-J])', a) or [''])[-1].upper()
    best = {}
    for arm in ('def21', 'mmlu32k', 'flooroff', 'r01any'):
        for r in json.load(open(f'{E2}/answers_{arm}.json')):
            q = Q.get(r['id']); th = r.get('reasoning')
            if not q or not th or len(th) < 200 or final(r.get('answer', '')) != str(q['answer']).strip().upper(): continue
            best.setdefault(r['id'], (th, r['answer']))
    ids = sorted(best, key=lambda i: hashlib.sha1(str(i).encode()).hexdigest())
    out = []
    for i in ids:
        th, ans = best[i]
        head = enc(f"<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n{Q[i]['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n")
        body = enc(f"{th.strip()}\n</think>\n\n{ans.strip()}<|im_end|>")
        out.append({'id': i, 'ids': head + body, 'start': len(head)})
    long = [o for o in out if len(o['ids']) >= 512 and o['start'] < 448]
    print(f'{len(out)} questions with a correct reply, {sum(len(o["ids"]) - o["start"] for o in out):,} reply words; {len(long)} long enough for a piece')
    train, val = long[:48], long[48:64]; used = {o['id'] for o in train + val}
    test = [o['id'] for o in out if o['id'] not in used]
    json.dump({'train': train, 'val': val, 'test_ids': test}, open('think_data.json', 'w'))
    print(f'fit on {len(train)} questions, check steps on {len(val)}, {len(test)} questions kept aside for answer tests')
    segs = json.load(open('../nextword/segs.json'))
    s = tk.encode('<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n', parse_special=True)
    print('encoding matches the engine\'s on the shared opening:', s == segs[0]['ids'][:len(s)])
