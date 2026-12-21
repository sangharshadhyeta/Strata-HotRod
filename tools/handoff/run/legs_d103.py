"""The step-mode session legs on 8095 (host, step mode) with the DeepSeek donor on 8102. Client only: no engine control here.
  leg 1: the four exact questions (plain Qwen), graded by their expected answers.
  leg 2: three step requests naming the donor (the panel's reasoning prompts d103, d083, d091); each: the streamed text with arrival
         times, the step record the server wrote (trigger, PARK/UNPARK, donor cut, hand-back), and /metrics polled during the donor part.
  leg 3: the four exact questions again, and one plain Qwen request.
Writes SS/leg1.json, SS/leg2_<id>.json, SS/leg3.json and SS/metrics_<id>.jsonl. Run: python3 -I legs.py <legs>."""
import json, os, subprocess, sys, threading, time, urllib.request

T = "/root/.claude/jobs/743230e4/tmp"
SS = f"{T}/seq_step2"
KEY = json.load(open(f"{T}/lan_server.info"))["api_key"]
HOST = "http://127.0.0.1:8095"
DONOR_NAME = "DeepSeek-V4.1-Flash"
PANEL = {json.loads(l)["id"]: json.loads(l) for l in open("/home/Projects/hotrod/Strata-living-merge/data/qdh_panel/panel.jsonl")}
EXACT = [("What is 17 times 23? Answer with the number only.", "391"),
         ("Name the capital of Australia in one word.", "Canberra"),
         ("Compute 2^20. Answer with just the number.", "1048576"),
         ("How many letters r are in the word strawberry? Answer with just the number.", "3")]
STEP_IDS = ["d103"]


def post(body, stream=False, timeout=3600):
    req = urllib.request.Request(HOST + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    return urllib.request.urlopen(req, timeout=timeout)


def plain(q, max_tokens=400):
    body = {"model": "q", "messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    with post(body) as r:
        d = json.load(r)
    return {"q": q, "answer": d["choices"][0]["message"]["content"], "finish": d["choices"][0].get("finish_reason"),
            "tokens": d["usage"]["completion_tokens"], "secs": round(time.time() - t, 1)}


def stream_step(prompt, rec_id, poll):
    body = {"model": DONOR_NAME, "messages": [{"role": "user", "content": prompt}], "stream": True}
    events, errors, t0 = [], [], time.time()
    with post(body) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            if b"[DONE]" in line:
                break
            obj = json.loads(line[5:])
            if "error" in obj:
                errors.append(obj["error"]["message"])
                continue
            d = (obj.get("choices") or [{}])[0].get("delta") or {}
            f = next((k for k in ("reasoning_content", "content") if d.get(k)), None)
            if f:
                events.append([round(time.time() - t0, 3), f, d[f]])
    return {"id": rec_id, "events": events, "errors": errors, "secs": round(time.time() - t0, 1)}


class Poll(threading.Thread):
    """/metrics polled once a second while a step runs: every key that contains 'donor' is kept with its value."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop_flag = threading.Event()
        self.rows = []

    def run(self):
        t0 = time.time()
        while not self.stop_flag.is_set():
            try:
                req = urllib.request.Request(HOST + "/metrics", headers={"Authorization": "Bearer " + KEY})
                m = json.load(urllib.request.urlopen(req, timeout=5))
                keep = {}

                def walk(o, path):
                    if isinstance(o, dict):
                        for k, v in o.items():
                            walk(v, path + [k])
                    elif "donor" in ".".join(path).lower():
                        keep[".".join(path)] = o
                walk(m, [])
                self.rows.append({"t": round(time.time() - t0, 2), **keep})
            except (OSError, ValueError):
                self.rows.append({"t": round(time.time() - t0, 2), "error": "metrics not answered"})
            self.stop_flag.wait(1.0)


def smi():
    return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def leg1():
    out = []
    for q, want in EXACT:
        a = plain(q)
        a["expected"] = want
        a["correct"] = want in a["answer"]
        out.append(a)
        print(f"[leg1] {want!r} in answer: {a['correct']} | {a['answer'][:80]!r} | {a['tokens']} tok {a['secs']} s", flush=True)
    json.dump(out, open(f"{SS}/leg1.json", "w"), indent=1)
    return all(x["correct"] for x in out)


def leg2():
    res = {}
    for rid in STEP_IDS:
        prompt = PANEL[rid]["prompt"]
        before = set(os.listdir(f"{SS}/records")) if os.path.isdir(f"{SS}/records") else set()
        poll = Poll()
        poll.start()
        print(f"[leg2] {rid}: smi before {smi()}", flush=True)
        s = stream_step(prompt, rid, poll)
        poll.stop_flag.set()
        poll.join()
        new = sorted(set(os.listdir(f"{SS}/records")) - before)
        rec = json.load(open(f"{SS}/records/{new[-1]}")) if new else None
        s["record"] = rec
        s["smi_after"] = smi()
        json.dump(s, open(f"{SS}/leg2_{rid}.json", "w"), indent=1, ensure_ascii=False)
        json.dump(poll.rows, open(f"{SS}/metrics_{rid}.jsonl", "w"))
        outcome = rec and rec.get("outcome")
        print(f"[leg2] {rid}: outcome {outcome}, secs {s['secs']}, errors {s['errors']}", flush=True)
        res[rid] = {"outcome": outcome, "errors": s["errors"]}
    return res


def leg3():
    out = {"exact": [], "plain": None}
    for q, want in EXACT:
        a = plain(q)
        a["expected"] = want
        a["correct"] = want in a["answer"]
        out["exact"].append(a)
        print(f"[leg3] {want!r} in answer: {a['correct']} | {a['answer'][:80]!r}", flush=True)
    out["plain"] = plain("Name one primary colour in one word.", max_tokens=200)
    print(f"[leg3] plain: {out['plain']['answer'][:80]!r}", flush=True)
    json.dump(out, open(f"{SS}/leg3.json", "w"), indent=1)
    return all(x["correct"] for x in out["exact"])


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3"]
    if "1" in which:
        print("leg1 correct:", leg1(), flush=True)
    if "2" in which:
        print("leg2:", leg2(), flush=True)
    if "3" in which:
        print("leg3 correct:", leg3(), flush=True)
    print("done", flush=True)
