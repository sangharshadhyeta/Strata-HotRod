#!/usr/bin/env python3
"""collect.py - the labelled answers that make_cvec.py fits a loop direction from.

Sends one request at a time to a running server (non-streaming) and writes one JSON line per item.
  LOOP    the recorded looping cases (cases.json): each continued from its prefix (strata_assistant_prefix),
          max_completion_tokens 1500, the case's own tools and reasoning effort.
  NORMAL  the fixed NORMAL_PROMPTS below, thinking on, the same cap, no tools.
Items alternate NORMAL, LOOP. Each line keeps the reply's content and reasoning text, so a LOOP label can be
checked by eye. make_cvec.py takes label overrides from its own file; this file never edits a label.

A line with status != 200 stops the run (exit 3). Rerun with --resume: finished items are skipped, the rest
are appended. The key is read from the key file and never printed.

  collect.py --url http://127.0.0.1:PORT --key-file KEY.json --out items.jsonl [--cases CASES] [--resume]
  collect.py --selftest
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

DEFAULT_CASES = "/root/.claude/jobs/743230e4/tmp/duo_design/cases.json"
MAX_TOKENS = 1500
REASONING_EFFORT = "high"

NORMAL_PROMPTS = [
    ("reasoning", "A train leaves at 9:40 and travels 180 km at 72 km/h, then waits 25 minutes at a station and continues 96 km at 48 km/h. When does it reach the final stop? Show the steps."),
    ("reasoning", "Three boxes hold 4, 9 and 17 apples. Apples may be moved one at a time between boxes, and each box must end with the same number. What is the fewest number of moves? Explain."),
    ("reasoning", "Is 2,147,483,647 prime? Give a short argument, not only the answer."),
    ("reasoning", "A bat and a ball cost 1.10 dollars together. The bat costs one dollar more than the ball. What does the ball cost? Check your answer."),
    ("reasoning", "If all bloops are razzies and some razzies are lazzies, can some bloops be lazzies? Answer yes or no and justify it briefly."),
    ("reasoning", "A river is 40 m wide and flows at 2 m/s. A boat moves at 3 m/s relative to the water and aims straight across. How far downstream does it land, and how long does the crossing take?"),
    ("code", "Write a Python function that returns the longest common prefix of a list of strings, with a short docstring and two example calls."),
    ("code", "Explain in plain words what a hash map does and why lookups are usually constant time. Then give a small C example that inserts and finds one key."),
    ("code", "Write a bash one-liner that lists the ten largest files under a directory, sorted by size, with human-readable sizes."),
    ("code", "Show a SQL query that returns each customer's total order amount for the last 30 days, with customers who have no orders shown as zero."),
    ("code", "Write a JavaScript function that debounces another function, with the wait time as an argument."),
    ("code", "What is the difference between a process and a thread? Give one case where threads are the wrong choice."),
    ("prose", "Write a short paragraph describing a harbor at dawn, in plain language, without using the word 'golden'."),
    ("prose", "Write a three-paragraph letter to a neighbour who keeps parking in front of your gate. Be polite and firm."),
    ("prose", "Summarize the main idea of the water cycle for a ten-year-old in five sentences."),
    ("prose", "Write a short story of about 150 words about a clockmaker who receives an unusual repair request."),
    ("prose", "Explain why people enjoy the sound of rain, in a calm, conversational tone, about 120 words."),
    ("prose", "Write a product description for a reusable water bottle, about 80 words, for a hiking audience."),
    ("lists", "List five practical ways to reduce household electricity use, with one sentence of reason for each."),
    ("lists", "Give a numbered checklist for preparing a small garden bed for spring planting."),
    ("lists", "List the steps to make a basic tomato sauce, from chopping to simmering, as numbered steps."),
    ("lists", "Name six rivers in Europe and the country or countries each one flows through, as a table."),
    ("lists", "Give a bulleted list of the pros and cons of working from home, four of each."),
    ("lists", "List four questions to ask before adopting a dog, and say why each one matters."),
]


def load_key(path):
    with open(path, encoding="utf-8") as f:
        key = json.load(f).get("api_key")
    if not isinstance(key, str) or not key:
        raise SystemExit("key file %s has no api_key string" % path)
    return key


def load_cases(path):
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    models = {c["request"].get("model") for c in cases}
    if len(models) != 1:
        raise SystemExit("cases name %d models; one model is expected: %s" % (len(models), sorted(map(str, models))))
    seqs = [c["seq"] for c in cases]
    if len(set(seqs)) != len(seqs):
        raise SystemExit("case seq values are not unique")
    return cases, models.pop()


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_plan(cases, model, normal_cases=None):
    loops = []
    for c in cases:
        body = copy.deepcopy(c["request"])
        body.pop("stream_options", None)
        body["stream"] = False
        body["max_completion_tokens"] = MAX_TOKENS
        body["strata_assistant_prefix"] = c["prefix"]
        loops.append({"id": "loop-%d" % c["seq"], "label": "loop", "kind": "loop", "case_seq": c["seq"],
                      "prefix_chars": len(c["prefix"]), "body": body})
    normals = []
    for k, (kind, text) in enumerate(NORMAL_PROMPTS, 1):
        body = {"model": model, "messages": [{"role": "user", "content": text}], "stream": False,
                "max_completion_tokens": MAX_TOKENS, "reasoning_effort": REASONING_EFFORT, "store": False}
        normals.append({"id": "normal-%02d" % k, "label": "normal", "kind": kind, "case_seq": None,
                        "prefix_chars": 0, "body": body})
    if normal_cases:        # matched normals: turns of the same long agent sessions that did not loop, instead of the short prompts
        normals = []
        for c in normal_cases:
            body = copy.deepcopy(c["request"])
            body.pop("stream_options", None)
            body["stream"] = False
            body["max_completion_tokens"] = MAX_TOKENS
            normals.append({"id": "normal-%d" % c["seq"], "label": "normal", "kind": "session", "case_seq": c["seq"],
                            "prefix_chars": 0, "body": body})
    plan = []
    for i in range(max(len(loops), len(normals))):
        if i < len(normals):
            plan.append(normals[i])
        if i < len(loops):
            plan.append(loops[i])
    ids = [p["id"] for p in plan]
    if len(set(ids)) != len(ids):
        raise SystemExit("item ids are not unique")
    for p in plan:
        p["body_sha"] = _sha(json.dumps(p["body"], sort_keys=True))
        p["prompt_chars"] = len(json.dumps(p["body"]["messages"], ensure_ascii=True))
    return plan


def post_chat(url, key, body, timeout):
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/v1/chat/completions"):
        endpoint += "/v1/chat/completions"
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(endpoint, data=data, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_record(item, sent, recv, resp=None, status=None, error=None):
    rec = {"id": item["id"], "label": item["label"], "kind": item["kind"], "case_seq": item["case_seq"],
           "body_sha": item["body_sha"], "prompt_chars": item["prompt_chars"], "prefix_chars": item["prefix_chars"],
           "sent_t": sent, "recv_t": recv, "status": status, "error": error}
    if resp is not None:
        choice = resp["choices"][0]
        msg = choice.get("message") or {}
        usage = resp.get("usage") or {}
        rec.update(status=200, error=None, finish_reason=choice.get("finish_reason"),
                   content=msg.get("content") or "", reasoning=msg.get("reasoning_content") or "",
                   completion_tokens=usage.get("completion_tokens"), usage=usage)
    return rec


def done_ids(path):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == 200:
                    done.add(rec["id"])
    return done


def run(args):
    key = load_key(args.key_file)
    cases, model = load_cases(args.cases)
    plan = build_plan(cases, model, load_cases(args.normal_cases)[0] if getattr(args, "normal_cases", None) else None)
    if os.path.exists(args.out) and not args.resume:
        raise SystemExit("%s exists; use --resume to append to it, or another --out" % args.out)
    done = done_ids(args.out) if args.resume else set()
    todo = [p for p in plan if p["id"] not in done]
    print("plan: %d items (%d loop, %d normal); %d already done; %d to send"
          % (len(plan), sum(p["label"] == "loop" for p in plan), sum(p["label"] == "normal" for p in plan),
             len(done), len(todo)))
    with open(args.out, "a" if args.resume else "w", encoding="utf-8") as out:
        for n, item in enumerate(todo, 1):
            sent = time.time()
            try:
                resp = post_chat(args.url, key, item["body"], args.timeout)
                rec = make_record(item, sent, time.time(), resp=resp)
            except urllib.error.HTTPError as e:
                rec = make_record(item, sent, time.time(), status=e.code, error="HTTP %d" % e.code)
            except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as e:
                rec = make_record(item, sent, time.time(), error="%s: %s" % (type(e).__name__, e))
            out.write(json.dumps(rec, ensure_ascii=True) + "\n")
            out.flush()
            if rec["status"] != 200:
                print("stopped at %s (%d/%d): %s" % (item["id"], n, len(todo), rec["error"]))
                print("rerun with --resume after the server is up; finished items are kept")
                return 3
            print("%3d/%d %-10s %-7s %5.1fs tokens=%s finish=%s"
                  % (n, len(todo), item["id"], item["label"], rec["recv_t"] - rec["sent_t"],
                     rec.get("completion_tokens"), rec.get("finish_reason")))
    return 0


# ---- self-test: a fake server on 127.0.0.1 (an ephemeral port), never the user's servers ----

SELFTEST_KEY = "selftest-key-not-real"


class _FakeServer(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer " + SELFTEST_KEY:
            self.send_response(401)
            self.end_headers()
            return
        _FakeServer.seen.append(body)
        text = "looping words" if "strata_assistant_prefix" in body else "a normal answer"
        reply = {"choices": [{"message": {"role": "assistant", "content": text, "reasoning_content": "thought"},
                              "finish_reason": "stop"}], "usage": {"completion_tokens": 7}}
        data = json.dumps(reply).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        pass


def selftest():
    failures = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what)
        if not ok:
            failures.append(what)

    tmp = tempfile.mkdtemp(prefix="collect_selftest_")
    key_path = os.path.join(tmp, "key.json")
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump({"api_key": SELFTEST_KEY}, f)
    wrong_path = os.path.join(tmp, "wrong.json")
    with open(wrong_path, "w", encoding="utf-8") as f:
        json.dump({"api_key": "wrong"}, f)
    tool = {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
    cases = [{"seq": s, "prefix": "prefix text %d" % s,
              "request": {"model": "m-test", "stream": True, "stream_options": {"include_usage": True},
                          "max_completion_tokens": 32000, "reasoning_effort": "high", "store": False,
                          "messages": [{"role": "user", "content": "go %d" % s}], "tools": [tool]}}
             for s in (2, 11)]
    cases_path = os.path.join(tmp, "cases.json")
    with open(cases_path, "w", encoding="utf-8") as f:
        json.dump(cases, f)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:%d" % server.server_address[1]
    ns = argparse.Namespace(url=url, key_file=key_path, cases=cases_path, timeout=30, resume=False,
                            out=os.path.join(tmp, "items.jsonl"))
    try:
        check(run(ns) == 0, "good key: run returns 0")
        recs = [json.loads(l) for l in open(ns.out, encoding="utf-8") if l.strip()]
        check(len(recs) == 26 and all(r["status"] == 200 for r in recs), "26 items (2 loop + 24 normal), all status 200")
        check(sum(r["label"] == "loop" for r in recs) == 2, "two loop items")
        loops = [b for b in _FakeServer.seen if "strata_assistant_prefix" in b]
        check(len(loops) == 2 and all(b["stream"] is False and "stream_options" not in b for b in loops),
              "loop bodies are non-streaming, no stream_options")
        check(all(b["max_completion_tokens"] == MAX_TOKENS and b["tools"] for b in loops),
              "loop bodies: max_completion_tokens 1500, tools kept")
        check(sorted(b["strata_assistant_prefix"] for b in loops) == ["prefix text 11", "prefix text 2"],
              "loop bodies carry each case's prefix as strata_assistant_prefix")
        normals = [b for b in _FakeServer.seen if "strata_assistant_prefix" not in b]
        check(len(normals) == 24 and all("tools" not in b and b["stream"] is False for b in normals),
              "normal bodies: no tools, non-streaming")
        check(all(r["content"] == "looping words" for r in recs if r["label"] == "loop")
              and all(r["content"] == "a normal answer" for r in recs if r["label"] == "normal"),
              "reply text is stored per item")
        before = len(_FakeServer.seen)
        ns.resume = True
        check(run(ns) == 0 and len(_FakeServer.seen) == before, "--resume with everything done sends nothing")
        bad = argparse.Namespace(url=url, key_file=wrong_path, cases=cases_path, timeout=30, resume=False,
                                 out=os.path.join(tmp, "bad.jsonl"))
        check(run(bad) == 3, "wrong key: run stops with exit 3")
        bad_recs = [json.loads(l) for l in open(bad.out, encoding="utf-8") if l.strip()]
        check(len(bad_recs) == 1 and bad_recs[0]["status"] == 401 and bad_recs[0]["id"] == "normal-01",
              "wrong key: one error line for the first item, the key is not in it")
        check(SELFTEST_KEY not in open(bad.out, encoding="utf-8").read(), "key text never written to the JSONL")
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(tmp, ignore_errors=True)
    if failures:
        print("collect selftest: %d FAILED" % len(failures))
        return 1
    print("collect selftest: all passed")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", help="server base URL, e.g. http://127.0.0.1:PORT")
    p.add_argument("--key-file", help="JSON file with the field api_key")
    p.add_argument("--out", help="JSONL to write (one line per item)")
    p.add_argument("--cases", default=DEFAULT_CASES, help="cases.json (default: the duo_design set)")
    p.add_argument("--normal-cases", help="JSON like --cases: normal turns of the same sessions, used instead of the short prompts")
    p.add_argument("--timeout", type=float, default=900.0, help="seconds per request (default 900)")
    p.add_argument("--resume", action="store_true", help="skip items already done in --out and append")
    p.add_argument("--selftest", action="store_true", help="run the self-test against a fake local server")
    args = p.parse_args(argv)
    if args.selftest:
        return selftest()
    missing = [n for n in ("url", "key_file", "out") if getattr(args, n) is None]
    if missing:
        p.error("required: --" + " --".join(m.replace("_", "-") for m in missing))
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
