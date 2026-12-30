#!/usr/bin/env python3
"""QDH phase 2, step R0: record the same text through two models, so that align.py can pair their layers token for token.

Four subcommands, in the order the lead runs them.  Nothing here starts or stops a server; the lead does that.

  prompts       build the prompt list (JSON lines: id, category, prompt).  Half of it is taken from the 80-question panel
                (discovery.jsonl: every second question), the rest are fixed varied prompts (code, prose, reasoning, math).
  gen     (G)   send each prompt to the model serving --url (temperature 0), save the full reply per model: content AND
                reasoning_content, one JSON line each.  Resumable: a prompt id already in --out is skipped.
  replay-build  build ONE replay file for both models: for each prompt, the conversation [user prompt, assistant reply]
                of model A and then of model B (same order), then plain-text slices of repo files, until --target-tokens.
  kinds         write the per-request kind sidecar (replay.kinds.jsonl: request, id, kind = model | repo, group) of a replay file;
                replay-build writes it too.  align.py --kinds reads it.  group = the prompt group: both models' replies to one
                prompt share it (gen:<tag>:fNNN -> fNNN); a repo slice is its own group (its source).
  replay  (R)   send every conversation of the replay file, in file order, with max_tokens 1 (the router trace, with
                STRATA_ROUTER_TRACE_PREFILL=1 and _EVERY=1 set by the lead, records every prompt token).

How the history reply is rendered: the chat template of both models (serve/chat_template.jinja of the model) renders an
assistant message's reasoning_content as the text inside <think>...</think> before its content, with preserve_thinking
defaulting to true.  The template does not drop it, so the replay sends reasoning_content as the message field itself.

Outputs go under /mnt/nvme/strata-data/qdh/ (default: fit-dev/).  Prompt caches: a prefix the server already holds is not
re-computed, so it leaves no prompt rows in the trace.  Clear the model's prompt cache before the replay (the recording
script does this for the old recordings) or the trace misses those rows.

Usage (the lead runs; the selftest uses a local fake server on an ephemeral port and touches no model):
  record_pair.py prompts --out /mnt/nvme/strata-data/qdh/fit-dev/prompts.jsonl --panel PANEL/discovery.jsonl
  record_pair.py gen --model-tag A --prompts P --out DIR/gen_A.jsonl --key-file KEY.json [--url http://127.0.0.1:8095]
                     [--max-tokens 4096] [--dry-run] [--tokenizer-dir DIR]
  record_pair.py replay-build --gen DIR/gen_A.jsonl --gen DIR/gen_B.jsonl --repo-file FILE [--repo-file FILE ...]
                     --target-tokens 100000 --tokenizer-dir DIR --out DIR/replay.jsonl [--dry-run]
  record_pair.py kinds --replay DIR/replay.jsonl [--out DIR/replay.kinds.jsonl]   (writes the sidecar of an existing replay file)
  record_pair.py replay --replay DIR/replay.jsonl --key-file KEY.json [--url ...] [--out DIR/replay_log_A.txt] [--dry-run]
  record_pair.py --selftest [--out DIR]

The key file is JSON with an "api_key" field (sent as a Bearer token, never printed).  stdlib only, plus `tokenizers` for
the token estimates when it is importable (otherwise chars / 3.5, said in the output).
Run: /usr/bin/python3 -I tools/qdh/record_pair.py ... (the server side is not touched by any dry run or selftest).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

DEFAULT_URL = "http://127.0.0.1:8095"
DEFAULT_OUT = "/mnt/nvme/strata-data/qdh/fit-dev"
DEFAULT_PANEL = "/root/.claude/jobs/743230e4/tmp/qdh_panel/discovery.jsonl"
CHARS_PER_TOKEN = 3.5          # the estimate when no tokenizer is importable (said in every output that uses it)

# Fixed varied prompts (about 20): code, prose, reasoning, math, and a few long ones.  The panel supplies the other half.
FIXED_PROMPTS = [
    ("code_py", "Write a Python function that merges two sorted lists into one sorted list without using sorted() or heapq. "
                "Include a short docstring and three asserts."),
    ("code_py", "Explain what this does, then give a faster version: def f(xs): return [x for x in xs if x in set(xs[:0]+xs)]"),
    ("code_c", "Write a C function that reverses a null-terminated string in place and returns its length. Explain the loop invariant."),
    ("code_bug", "This Python code is meant to count word frequencies but returns wrong counts. Find the bug and fix it:\n"
                 "def count(text):\n    d = {}\n    for w in text.split(' '):\n        d[w] = d.get(w, 0) + 1\n    return d\n"
                 "print(count('a b  a'))"),
    ("code_sql", "Write one SQL query that lists each customer name with their number of orders in 2024, most orders first, "
                 "including customers with zero orders. Tables: customers(id, name), orders(id, customer_id, created_at)."),
    ("code_shell", "Write a bash one-liner that prints the ten largest files under /var/log, largest first, with human-readable sizes."),
    ("prose", "Write a 150-word paragraph explaining to a high-school student why the sky is blue."),
    ("prose", "Summarise the plot of a fictional story about a lighthouse keeper who finds a letter in a bottle. Keep it under 120 words."),
    ("prose", "Write a polite email declining a meeting invitation for Thursday because of a conflicting deadline, offering two alternative times."),
    ("prose", "List five practical tips for keeping a houseplant alive through winter, one sentence each."),
    ("reason", "Three boxes are labelled 'apples', 'oranges' and 'mixed', and every label is wrong. You may take one fruit from one box "
               "without looking. Which box do you pick from, and how do you label all three correctly? Explain briefly."),
    ("reason", "A train leaves at 09:40 and the trip takes 2 hours 35 minutes, but the clock on the platform is 7 minutes fast. "
               "When does the train really arrive? Show each step."),
    ("reason", "Which is heavier: a kilogram of feathers or a kilogram of steel? Answer, then justify in three sentences."),
    ("math", "Find all integers n with 1 <= n <= 100 such that n^2 + n + 41 is divisible by 7. Give the list and the count."),
    ("math", "What is the derivative of x^3 * sin(x)? Give the result in simplified form."),
    ("math", "A rectangle has perimeter 36 and its diagonal is 10. Find its area."),
    ("math", "Compute the sum of the first 50 odd positive integers, then check it with the formula."),
    ("long", "Here is a list of 30 numbers: 14, 7, 99, 3, 58, 21, 6, 77, 40, 12, 88, 5, 61, 30, 9, 45, 2, 71, 26, 18, 53, 4, 90, "
             "33, 16, 67, 1, 84, 29, 50. Sort them ascending, give the median, and the number of primes among them."),
    ("long", "Describe, step by step, how a hash table with separate chaining handles insertion, lookup and deletion, and what "
             "happens to its load factor when it grows. Keep each step to one sentence."),
    ("long", "Plan a three-day itinerary for a first visit to a city of your choice, with morning, afternoon and evening for each day."),
    ("long", "Translate the following into French and then back into English, and point out any meaning that was lost: "
             "'The early bird catches the worm, but the second mouse gets the cheese.'"),
]


# ---------------------------------------------------------------- tokens (an estimate; the trace counts the real ones)
_TOK = {}


def token_counter(tokenizer_dir):
    """A function text -> token count.  The model's own tokenizer.json when `tokenizers` is importable; else chars / 3.5.
    Returns (counter, label)."""
    if tokenizer_dir and "tok" not in _TOK:
        try:
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
            _TOK["tok"] = (lambda s: len(tk.encode(s, add_special_tokens=False).ids), "tokenizer.json (estimate)")
        except Exception as e:                                       # noqa: BLE001 - any failure falls back, and says so
            _TOK["tok"] = (lambda s: int(len(s) / CHARS_PER_TOKEN) + 1, "chars/%.1f (tokenizer unavailable: %s)" % (
                CHARS_PER_TOKEN, type(e).__name__))
    if "tok" in _TOK:
        return _TOK["tok"]
    return (lambda s: int(len(s) / CHARS_PER_TOKEN) + 1, "chars/%.1f (no tokenizer given)" % CHARS_PER_TOKEN)


def read_key(path):
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)["api_key"]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def write_jsonl_line(f, obj):
    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    f.flush()


# ---------------------------------------------------------------- prompts
def kind_of(conv):
    """The kind of one replay conversation, from its source: 'model' (a model's reply to a prompt) or 'repo' (a slice of repo text)."""
    src = conv["source"]
    if src.startswith("gen:"):
        return "model"
    if src.startswith("repo:"):
        return "repo"
    raise ValueError("replay conversation %s has an unknown source %r" % (conv.get("id"), src))


def group_of(conv):
    """The prompt group of one replay conversation: the prompt id for a model reply (both models' replies to one prompt share it,
    so a prompt is in one split whichever reply it is), the source itself for a repo slice (its own group)."""
    src = conv["source"]
    if src.startswith("gen:"):
        return src.split(":")[-1]
    if src.startswith("repo:"):
        return src
    raise ValueError("replay conversation %s has an unknown source %r" % (conv.get("id"), src))


def kinds_rows(convs):
    """The per-request kind sidecar of a replay file: one line per conversation, in file order.  The engine numbers the requests of a
    replay 1, 2, ... in the order they are sent (the replay is sent in file order), so 'request' is the RTR2 request number."""
    return [{"request": i + 1, "id": c["id"], "kind": kind_of(c), "group": group_of(c)} for i, c in enumerate(convs)]


def kinds_path(replay_path):
    return os.path.splitext(replay_path)[0] + ".kinds.jsonl"


def write_kinds(replay_path, out_path=None):
    """Writes the sidecar (kinds_path by default) from a replay file.  Returns (path, counts by kind)."""
    convs = read_jsonl(replay_path)
    rows = kinds_rows(convs)
    out_path = out_path or kinds_path(replay_path)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            write_jsonl_line(f, r)
    counts = {}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    return out_path, counts


def cmd_prompts(args):
    panel = read_jsonl(args.panel) if args.panel else []
    rows = [{"id": "f%03d" % i, "category": cat, "prompt": text, "source": "fixed"}
            for i, (cat, text) in enumerate(FIXED_PROMPTS)]
    for i, q in enumerate(panel[::2]):                           # every second panel question
        rows.append({"id": "p" + str(q.get("id", i)), "category": q.get("category", "panel"), "prompt": q["prompt"],
                     "source": "panel"})
    if args.n and len(rows) > args.n:
        rows = rows[:args.n]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            write_jsonl_line(f, r)
    print("wrote %d prompts to %s (%d fixed, %d from the panel)" % (
        len(rows), args.out, sum(1 for r in rows if r["source"] == "fixed"), sum(1 for r in rows if r["source"] == "panel")))
    return 0


# ---------------------------------------------------------------- server calls
def chat(url, key, body, timeout=3600):
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": "Bearer " + key} if key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ---------------------------------------------------------------- phase G
def cmd_gen(args):
    prompts = read_jsonl(args.prompts)
    if args.limit:
        prompts = prompts[:args.limit]
    done = {r["prompt_id"] for r in read_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [p for p in prompts if p["id"] not in done]
    count, label = token_counter(args.tokenizer_dir)
    est = sum(count(p["prompt"]) for p in todo)
    if args.dry_run:
        print("gen dry run: model tag %s, %d prompts (%d already done in %s), prompt tokens about %d (%s), max_tokens %d, "
              "no request sent" % (args.model_tag, len(todo), len(done), args.out, est, label, args.max_tokens))
        return 0
    key = read_key(args.key_file)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as out:
        for i, p in enumerate(todo):
            body = {"model": "x", "temperature": 0, "max_tokens": args.max_tokens, "stream": False,
                    "messages": [{"role": "user", "content": p["prompt"]}]}
            t0 = time.time()
            d = chat(args.url, key, body)
            ch = d["choices"][0]
            msg = ch.get("message", {})
            write_jsonl_line(out, {"model_tag": args.model_tag, "prompt_id": p["id"], "category": p.get("category"),
                                   "content": msg.get("content") or "", "reasoning_content": msg.get("reasoning_content") or "",
                                   "finish_reason": ch.get("finish_reason"), "usage": d.get("usage"),
                                   "seconds": round(time.time() - t0, 2)})
            print("[%d/%d] %s %s finish=%s" % (i + 1, len(todo), args.model_tag, p["id"], ch.get("finish_reason")), flush=True)
    return 0


# ---------------------------------------------------------------- phase R: build
def conversation_of(gen_row, prompt_text):
    """The history conversation of one reply: user prompt, then the assistant turn with its reasoning and its content."""
    return [{"role": "user", "content": prompt_text},
            {"role": "assistant", "content": gen_row["content"], "reasoning_content": gen_row["reasoning_content"]}]


def cmd_replay_build(args):
    count, label = token_counter(args.tokenizer_dir)
    gens = []                                                   # [(model tag, {prompt_id: row})] in the order given
    prompts = {}
    if args.prompts:
        prompts = {p["id"]: p["prompt"] for p in read_jsonl(args.prompts)}
    for path in args.gen:
        rows = read_jsonl(path)
        gens.append({r["prompt_id"]: r for r in rows})
    if not gens:
        raise SystemExit("replay-build needs at least one --gen file")
    # the prompt ids that every model answered, in the first model's order (the same order for every model)
    order = [pid for pid in dict.fromkeys(r["prompt_id"] for r in read_jsonl(args.gen[0]))
             if all(pid in g for g in gens)]
    convs, tokens = [], 0
    for pid in order:
        ptext = prompts.get(pid)
        if ptext is None:                                       # the gen rows hold replies, not the prompt text
            raise SystemExit("prompt text for %s not found: give --prompts (the list the gen files were run on)" % pid)
        for g in gens:
            row = g[pid]
            conv = conversation_of(row, ptext)
            text = ptext + row["content"] + row["reasoning_content"]
            convs.append({"id": "rp%04d" % len(convs), "source": "gen:%s:%s" % (row["model_tag"], pid), "messages": conv})
            tokens += count(text)
    slices = []
    for path in args.repo_file:
        with open(path, encoding="utf-8", errors="replace") as f:
            s = f.read()
        for i in range(0, len(s), args.slice_chars):
            piece = s[i:i + args.slice_chars]
            if piece.strip():
                slices.append({"source": "repo:%s@%d" % (os.path.basename(path), i), "text": piece})
    added = 0
    for sl in slices:
        if tokens >= args.target_tokens:
            break
        msg = [{"role": "user", "content": "Here is a text. Read it.\n\n" + sl["text"]}]
        convs.append({"id": "rp%04d" % len(convs), "source": sl["source"], "messages": msg})
        tokens += count(sl["text"])
        added += 1
    if args.dry_run:
        print("replay-build dry run: %d conversations from %d gen files (%d prompts), %d repo slices of %d chars available, "
              "%d used; total tokens about %d (%s); target %d. Same file is sent to both models: per model the same count "
              "plus each template's own markers." % (len(convs), len(gens), len(order), len(slices), args.slice_chars, added,
                                                     tokens, label, args.target_tokens))
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for c in convs:
            write_jsonl_line(f, c)
    kp, counts = write_kinds(args.out)
    print("wrote %d conversations to %s, total tokens about %d (%s); kinds %s written to %s" % (
        len(convs), args.out, tokens, label, counts, kp))
    return 0


def cmd_kinds(args):
    """Writes the kind sidecar of an existing replay file (one line per conversation: request, id, kind), from the file itself."""
    kp, counts = write_kinds(args.replay, args.out)
    print("wrote %s: kinds %s" % (kp, counts))
    return 0


# ---------------------------------------------------------------- phase R: replay
def cmd_replay(args):
    convs = read_jsonl(args.replay)
    count, label = token_counter(args.tokenizer_dir)
    est = sum(count(" ".join(m["content"] for m in c["messages"])) for c in convs)
    if args.dry_run:
        print("replay dry run: %d conversations, about %d tokens (%s), max_tokens 1 each, no request sent" % (
            len(convs), est, label))
        return 0
    key = read_key(args.key_file)
    out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    try:
        for i, c in enumerate(convs):
            body = {"model": "x", "max_tokens": 1, "temperature": 0, "messages": c["messages"]}
            t0 = time.time()
            d = chat(args.url, key, body)
            tm = d.get("timings", {})
            out.write("%s %s prompt_n=%s %.1fs\n" % (c["id"], c["source"], tm.get("prompt_n"), time.time() - t0))
            out.flush()
    finally:
        if args.out:
            out.close()
    return 0


# ---------------------------------------------------------------- selftest (a fake server on an ephemeral port)
def selftest(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    seen = []

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(n))
            seen.append(body)
            last = body["messages"][-1]
            if body["max_tokens"] == 1:
                reply = {"timings": {"prompt_n": 7}}
            else:
                reply = {"choices": [{"finish_reason": "stop", "message": {
                    "content": "answer to " + last["content"][:10], "reasoning_content": "thinking"}}],
                    "usage": {"completion_tokens": 3}}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d" % srv.server_address[1]
    ok = True
    try:
        pf = os.path.join(out_dir, "st_prompts.jsonl")
        with open(pf, "w", encoding="utf-8") as f:
            for i, t in enumerate(["first question about sorting", "second question about prose"]):
                write_jsonl_line(f, {"id": "t%d" % i, "category": "c", "prompt": t})
        keyf = os.path.join(out_dir, "st_key.json")
        with open(keyf, "w") as f:
            json.dump({"api_key": "test-key"}, f)
        g = os.path.join(out_dir, "st_gen_A.jsonl")
        if os.path.exists(g):
            os.remove(g)
        ns = argparse.Namespace(model_tag="A", prompts=pf, out=g, key_file=keyf, url=url, max_tokens=64, limit=0,
                                dry_run=False, tokenizer_dir=None)
        cmd_gen(ns)
        rows = read_jsonl(g)
        ok &= len(rows) == 2 and rows[0]["reasoning_content"] == "thinking" and rows[0]["content"].startswith("answer to")
        cmd_gen(ns)                                             # resume: nothing new
        ok &= len(read_jsonl(g)) == 2
        g2 = os.path.join(out_dir, "st_gen_B.jsonl")
        with open(g2, "w", encoding="utf-8") as f:
            for r in rows:
                write_jsonl_line(f, dict(r, model_tag="B", content="B says " + r["content"]))
        rp = os.path.join(out_dir, "st_replay.jsonl")
        ns2 = argparse.Namespace(gen=[g, g2], prompts=pf, repo_file=[os.path.abspath(__file__)], slice_chars=400,
                                 target_tokens=10 ** 9, tokenizer_dir=None, out=rp, dry_run=False)
        cmd_replay_build(ns2)
        convs = read_jsonl(rp)
        ok &= len(convs) > 4 and convs[0]["source"].startswith("gen:A:") and convs[1]["source"].startswith("gen:B:")
        ok &= convs[0]["messages"][1]["reasoning_content"] == "thinking"
        n_before = len(seen)
        ns3 = argparse.Namespace(replay=rp, key_file=keyf, url=url, out=os.path.join(out_dir, "st_replay_log.txt"),
                                 dry_run=False, tokenizer_dir=None)
        cmd_replay(ns3)
        sent = seen[n_before:]
        ok &= len(sent) == len(convs) and all(b["max_tokens"] == 1 and b["temperature"] == 0 for b in sent)
        ok &= [b["messages"] for b in sent] == [c["messages"] for c in convs]      # same file, same order
        kp = os.path.join(out_dir, "st_replay.kinds.jsonl")
        ok &= os.path.exists(kp)                                                      # replay-build wrote the sidecar
        side = read_jsonl(kp)
        ok &= [s_["request"] for s_ in side] == list(range(1, len(convs) + 1)) and [s_["id"] for s_ in side] == [c["id"] for c in convs]
        ok &= {s_["kind"] for s_ in side} == {"model", "repo"} and all(
            s_["kind"] == ("model" if c["source"].startswith("gen:") else "repo") for s_, c in zip(side, convs))
        ok &= all(s_["group"] == group_of(c) for s_, c in zip(side, convs))           # the group field, from the source
        ok &= side[0]["group"] == side[1]["group"] and side[0]["group"] != side[2]["group"]   # A and B replies to one prompt
        ns4 = argparse.Namespace(replay=rp, out=os.path.join(out_dir, "st_kinds_again.jsonl"))
        ok &= cmd_kinds(ns4) == 0 and read_jsonl(ns4.out) == side                     # the kinds subcommand, same file
        print("RECORD_PAIR SELFTEST: gen rows %d, replay conversations %d, replay requests %d" % (len(rows), len(convs), len(sent)))
    finally:
        srv.shutdown()
    print("RECORD_PAIR SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=None, help="selftest: its directory")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("prompts")
    p.add_argument("--out", default=os.path.join(DEFAULT_OUT, "prompts.jsonl"))
    p.add_argument("--panel", default=DEFAULT_PANEL)
    p.add_argument("--n", type=int, default=60, help="total prompts (fixed first, then panel)")
    p.set_defaults(fn=cmd_prompts)
    p = sub.add_parser("gen")
    p.add_argument("--model-tag", required=True, help="a label for the file's rows (the model that answers --url)")
    p.add_argument("--prompts", default=os.path.join(DEFAULT_OUT, "prompts.jsonl"))
    p.add_argument("--out", required=True)
    p.add_argument("--key-file")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tokenizer-dir", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_gen)
    p = sub.add_parser("replay-build")
    p.add_argument("--gen", action="append", required=True, help="a gen file (repeat: the model order is the order given)")
    p.add_argument("--prompts", default=os.path.join(DEFAULT_OUT, "prompts.jsonl"), help="the prompt list the gen files used")
    p.add_argument("--repo-file", action="append", default=[], help="a text file to slice (repeat)")
    p.add_argument("--slice-chars", type=int, default=6000)
    p.add_argument("--target-tokens", type=int, default=100000)
    p.add_argument("--tokenizer-dir", default=None)
    p.add_argument("--out", default=os.path.join(DEFAULT_OUT, "replay.jsonl"))
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_replay_build)
    p = sub.add_parser("kinds", help="write the per-request kind sidecar of an existing replay file")
    p.add_argument("--replay", required=True)
    p.add_argument("--out", default=None, help="default: the replay file's name with .kinds.jsonl")
    p.set_defaults(fn=cmd_kinds)
    p = sub.add_parser("replay")
    p.add_argument("--replay", required=True)
    p.add_argument("--key-file")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--tokenizer-dir", default=None)
    p.add_argument("--out", default=None, help="the per-conversation log (default: stdout)")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_replay)
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest(args.out or os.path.join(DEFAULT_OUT, "selftest-record-pair"))
    if not getattr(args, "fn", None):
        ap.error("a subcommand (prompts, gen, replay-build, replay) or --selftest is required")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
