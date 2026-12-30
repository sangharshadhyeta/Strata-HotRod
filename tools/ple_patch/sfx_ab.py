import json, re, sys, time, urllib.request
leg, out_path = sys.argv[1], sys.argv[2]
SETS = {
 "A": ["Write a Python function that merges two sorted lists into one sorted list without using sort(), with a docstring and two tests.",
       "Write a bash script that counts the lines of every .py file under the current directory and prints the total.",
       "Explain in five sentences how a hash table handles collisions.",
       "Explain in five sentences what a mutex is and why it is needed.",
       "What is 48 times 37? Reply with the number only.",
       "What is the sum of the first 40 odd numbers? Reply with the number only."],
 "B": ["Write a Python function that removes duplicates from a list while keeping the first occurrence order, with a docstring and two tests.",
       "Write a bash script that lists the ten largest files under the current directory with human readable sizes.",
       "Explain in five sentences how a B-tree keeps itself balanced.",
       "Explain in five sentences what a semaphore is and how it differs from a mutex.",
       "What is 52 times 29? Reply with the number only.",
       "What is the sum of the first 50 odd numbers? Reply with the number only."]}
EXPECT = {"A": {4: "1776", 5: "1600"}, "B": {4: "1508", 5: "2500"}}
prompts = SETS[leg]
cfg = json.load(open("qwen4_cfg.json")); key = json.load(open("lan_server.info"))["api_key"]
LOG = "lan_server.log"
def ask(p):
    body = {"model": cfg.get("model_name", "qwen4"), "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 500, "stream": False}
    req = urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    size0 = __import__("os").path.getsize(LOG)
    t0 = time.time(); j = json.load(urllib.request.urlopen(req, timeout=900)); dt = time.time() - t0
    time.sleep(1.0)
    with open(LOG, "rb") as f:
        f.seek(size0); new = f.read().decode("utf8", "replace")
    m = re.findall(r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)(?:, drafts accepted (\d+) of (\d+))?", new)
    g = m[-1] if m else None
    msg = j["choices"][0]["message"]
    return {"tokens": j["usage"]["completion_tokens"], "seconds": round(dt, 2), "engine_tok_s": float(g[2]) if g else None,
            "drafts": (f"{g[3]}/{g[4]}" if g and g[3] else None), "content": msg.get("content")}
with open(out_path, "w") as out:
    for run in (1, 2):
        for i, p in enumerate(prompts):
            r = ask(p); r.update({"leg": leg, "run": run, "prompt": i, "text": p[:60]})
            if i in EXPECT[leg]: r["expected"] = EXPECT[leg][i]; r["exact_ok"] = (r["content"] or "").strip().strip(".").split()[-1:] == [EXPECT[leg][i]] or (r["content"] or "").strip() == EXPECT[leg][i]
            out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
            print(f"run {run} prompt {i}: {r['tokens']} tokens, engine {r['engine_tok_s']} tok/s, drafts {r['drafts']}", flush=True)
