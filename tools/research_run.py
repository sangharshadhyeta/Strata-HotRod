"""A scripted research run against a running Strata server: one long document, then many different questions.

Reads the document once, then asks each question and reports, per question, the time to the first streamed token and
the whole request, and the run's total.  Greedy (temperature 0), so two runs of the same file give the same answers and
a change in how the server keeps the document (the shared prefix below) can be compared answer by answer.

    python tools/research_run.py --url http://127.0.0.1:8080 --doc paper.txt --questions questions.txt
    python tools/research_run.py --doc paper.txt --questions q.txt --prefix off --json base.json
    python tools/research_run.py --doc paper.txt --questions q.txt --prefix on  --json fork.json
    python tools/research_run.py --compare base.json fork.json

--layout split  (the default): the document is the first message, the question the second.
--layout joined: one message, "document + question" (a client that cannot split them).
--prefix on: the request carries "strata_prefix" naming the document as the shared prefix (docs/DETAILS.md): the
server reads it once and every question starts from it.  off: the field is left out.
--parallel N: N questions at a time (the server needs "parallel": N for them to run together).

Questions file, two forms (plain form: one question per non-blank line):
  plain text:  What is it?
  JSON lines:  {"id": "d001", "category": "...", "difficulty": "...", "prompt": "...", "answer": "34", "token_need": 16000}
  "answer" is the expected answer, kept for the reader; no code judges right or wrong from it.  "token_need" raises
  --max-tokens for that one question (it never lowers it).  Without --doc each question is sent alone as one message
  (and --prefix is ignored).  Each result row keeps id, split, category, difficulty and answer, and the metadata:
  finish_reason, completion_tokens, reasoning_chars, reasoning_content (the full thinking), content (the final text),
  seconds, timings (the server's, when it returns them).

--split heldout|fit|all  (default all): a deterministic held-out half of each category, chosen by a sha256 of the id
  (see assign_splits).  The split is written into every result row, so it does not change between runs or machines.

Three-leg panel (host alone, donor alone, hybrid) on data/qdh_panel/panel.jsonl.  Each leg runs against its own server
and writes its own results file; the reader then fills the verdicts by hand:

  python tools/research_run.py --url URL --api-key KEY --questions data/qdh_panel/panel.jsonl \\
      --max-tokens 6000 --split all --json results-host.json
      (the same command for the donor leg and the hybrid leg, each against its own server)
  python tools/research_run.py review host=results-host.json donor=results-donor.json hybrid=results-hybrid.json \\
      --out review.md --verdicts verdicts.tsv
      (writes the review sheet and a blank verdict template; an existing verdicts file is never overwritten)
  The reader opens review.md and fills verdicts.tsv by hand: one row per question and leg, verdict = right | wrong |
  damaged (damaged = a loop, a dropped or garbled token, a leaked control token; wrong = a clean but incorrect
  answer), note = a short reason.  A blank verdict is "not judged" and is left out of every count.  The expected
  answer and the final-answer column in the sheet are shown for reading only: the verdict is the reader's.
  python tools/research_run.py table host=results-host.json donor=results-donor.json hybrid=results-hybrid.json \\
      --verdicts verdicts.tsv --host host --donor donor --hybrid hybrid
      (per-question table, totals per leg for fit and heldout, and the donor-win, control, disqualifying (host right,
      hybrid not right) and hybrid-gain lists.  --host, --donor, --hybrid name the legs given above.)

--compare A.json B.json compares two saved plain runs by their answer text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

VERDICTS = ("right", "wrong", "damaged")
TSV_HEADER = "id\tleg\tverdict\tnote"


def request_body(doc: str | None, question: str, layout: str, prefix: bool, max_tokens: int, model: str | None) -> dict:
    if doc is None:
        body = {"messages": [{"role": "user", "content": question}]}
    elif layout == "joined":
        body = {"messages": [{"role": "user", "content": doc + "\n\nQuestion: " + question + "\nAnswer:"}]}
        if prefix:
            body["strata_prefix"] = {"message": 0, "chars": len(doc) + 2}
    else:
        body = {"messages": [{"role": "user", "content": doc}, {"role": "user", "content": question}]}
        if prefix:
            body["strata_prefix"] = {"messages": 1}
    body.update(temperature=0, max_tokens=max_tokens, stream=True)
    if model:
        body["model"] = model
    return body


def ask(url: str, body: dict, headers: dict, timeout: float) -> dict:
    t0 = time.time()
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    first, parts, thinking, content = None, [], [], []
    finish, usage, timings = None, None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            event = json.loads(line[5:])
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            if isinstance(event.get("timings"), dict):
                timings = event["timings"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                think, text = delta.get("reasoning_content") or "", delta.get("content") or ""
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                piece = think + text
                if piece and first is None:
                    first = time.time() - t0
                parts.append(piece)
                thinking.append(think)
                content.append(text)
    return {"ttft_s": round(first or 0.0, 3), "wall_s": round(time.time() - t0, 2), "text": "".join(parts),
            "content": "".join(content), "reasoning_content": "".join(thinking), "finish_reason": finish,
            "completion_tokens": (usage or {}).get("completion_tokens"), "timings": timings}


def assign_splits(questions: list[dict]) -> dict[str, str]:
    """Deterministic held-out half: within each category the ids are ordered by sha256(id); the first len//2 of that
    order are "heldout", the rest "fit".  No randomness at run time: the same ids give the same split everywhere."""
    groups: dict[str, list[str]] = {}
    for qn in questions:
        groups.setdefault(qn.get("category", ""), []).append(qn["id"])
    split: dict[str, str] = {}
    for ids in groups.values():
        order = sorted(ids, key=lambda i: (hashlib.sha256(i.encode("utf-8")).hexdigest(), i))
        held = set(order[: len(order) // 2])
        for i in ids:
            split[i] = "heldout" if i in held else "fit"
    return split


def load_questions(path: str) -> list[dict]:
    """Questions in file order.  Each has q (its index among the questions), id, prompt, and any of answer,
    category, difficulty, token_need that the JSON line carries."""
    qs: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        q = len(qs)
        if s.startswith("{"):
            obj = json.loads(s)
            if not obj.get("prompt"):
                raise ValueError("question %d has no prompt" % q)
            item = dict(obj)
            item["id"] = obj.get("id") or "q%03d" % q
        else:
            item = {"prompt": s, "id": "q%03d" % q}
        item["q"] = q
        qs.append(item)
    ids = [x["id"] for x in qs]
    if len(set(ids)) != len(ids):
        raise ValueError("question ids are not unique")
    return qs


def run(args) -> dict:
    doc = Path(args.doc).read_text(encoding="utf-8", errors="replace") if args.doc else None
    if doc is not None and args.limit_chars:
        doc = doc[:args.limit_chars]
    all_qs = load_questions(args.questions)
    split_of = assign_splits(all_qs)
    questions = [x for x in all_qs if args.split == "all" or split_of[x["id"]] == args.split]
    questions = questions[:args.n] if args.n else questions
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key
    rows: list[dict | None] = [None] * len(questions)
    started = time.time()
    for k in range(0, len(questions), max(1, args.parallel)):
        group = list(range(k, min(k + max(1, args.parallel), len(questions))))

        def one(i):
            qn = questions[i]
            cap = max(args.max_tokens, int(qn.get("token_need") or 0))
            long_prompt = len(qn["prompt"]) > 500
            meta = {"q": qn["q"], "id": qn["id"], "split": split_of[qn["id"]], "max_tokens": cap,
                    "prompt_head": qn["prompt"][:300] if long_prompt else qn["prompt"],
                    "prompt_tail": qn["prompt"][-200:] if long_prompt else "",
                    "prompt_chars": len(qn["prompt"])}
            for key in ("answer", "category", "difficulty", "token_need"):
                if key in qn:
                    meta[key] = qn[key]
            try:
                body = request_body(doc, qn["prompt"], args.layout, args.prefix == "on", cap, args.model)
                got = ask(args.url, body, headers, args.timeout)
                rows[i] = {**meta, **got, "reasoning_chars": len(got["reasoning_content"]), "seconds": got["wall_s"]}
            except Exception as e:  # noqa: BLE001 - a failed question is reported, the run goes on
                rows[i] = {**meta, "error": repr(e)}
        threads = [threading.Thread(target=one, args=(i,)) for i in group]
        [t.start() for t in threads]
        [t.join() for t in threads]
        for i in group:
            r = rows[i]
            print(f"q{r['q']:02d}  first token {r.get('ttft_s', '-')} s  total {r.get('wall_s', '-')} s  "
                  f"{r.get('error') or repr(r['text'][:60])}", flush=True)
    out = {"url": args.url, "layout": args.layout, "prefix": args.prefix, "split": args.split,
           "doc_chars": len(doc) if doc is not None else 0, "questions": rows,
           "total_s": round(time.time() - started, 1)}
    later = [r["ttft_s"] for r in rows[1:] if "ttft_s" in r]
    if later:
        out["first_token_median_after_first_s"] = round(statistics.median(later), 3)
    print(f"total {out['total_s']} s" + (f", median first token after the first question {out['first_token_median_after_first_s']} s"
                                         if later else ""), flush=True)
    return out


def compare(a_path: str, b_path: str) -> int:
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a_path, b_path))
    same = diff = 0
    for x, y in zip(a["questions"], b["questions"]):
        if "text" in x and "text" in y:
            if x["text"] == y["text"]:
                same += 1
            else:
                diff += 1
                print(f"q{x['q']:02d}: the answers differ")
    print(f"{same} answers identical, {diff} differ; total {a['total_s']} s -> {b['total_s']} s; median first token "
          f"{a.get('first_token_median_after_first_s')} s -> {b.get('first_token_median_after_first_s')} s")
    return 1 if diff else 0


# ---------------------------------------------------------------- review and table (no server, no judging)

def parse_legs(pairs: list[str]) -> list[tuple[str, str]]:
    legs: list[tuple[str, str]] = []
    for p in pairs:
        name, sep, path = p.partition("=")
        if not sep or not name or not path:
            raise SystemExit("a leg is NAME=RESULTS.json, got: %r" % p)
        if name in [n for n, _ in legs]:
            raise SystemExit("leg name given twice: %s" % name)
        legs.append((name, path))
    return legs


def load_leg(path: str) -> tuple[dict, dict[str, dict], list[str]]:
    """The leg's rows keyed by id (old files without ids use the same q%03d scheme as load_questions)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows, order = {}, []
    for r in data["questions"]:
        key = r.get("id") or "q%03d" % r["q"]
        rows[key] = r
        order.append(key)
    return data, rows, order


def final_text(row: dict) -> str:
    """Display only: the text of the last ANSWER: line, else the tail of the final text (nothing is judged here)."""
    content = row.get("content")
    if content is None:
        return "(no content field in this file)"
    at = content.rfind("ANSWER:")
    if at >= 0:
        return content[at + len("ANSWER:"):].split("\n", 1)[0].strip()
    return "(no ANSWER line) ..." + content[-200:].strip()


def cell(s) -> str:
    return str(s).replace("\n", " ").replace("|", "\\|")


def review_text(legs, rows_by_leg, ids_order) -> tuple[str, int]:
    out = ["# QDH panel review sheet", "",
           "Display only. The verdict for each leg is written by hand in the verdicts file (right, wrong, damaged).",
           "Red flags: thinking more than 3 times the median of the legs for that question, or finish reason length.", ""]
    flagged = 0
    for qid in ids_order:
        present = [(name, rows_by_leg[name][qid]) for name, _ in legs if qid in rows_by_leg[name]]
        first = present[0][1]
        head = "### %s  (%s, %s, %s)" % (qid, first.get("category", "-"), first.get("difficulty", "-"), first.get("split", "-"))
        shown = first.get("prompt_head", "") + (" ... " + first["prompt_tail"] if first.get("prompt_tail") else "")
        think_vals = [r["reasoning_chars"] for _, r in present if r.get("reasoning_chars") is not None]
        median = statistics.median(think_vals) if think_vals else None
        out += [head, "", "**Prompt (shortened):** " + cell(shown), "",
                "**Expected answer (for reading only):** " + cell(first.get("answer", "(none in the questions file)")),
                "", "| leg | final answer (display only) | finish | thinking chars | flags |", "|---|---|---|---|---|"]
        for name, r in present:
            flags = []
            if median is not None and r.get("reasoning_chars") is not None and r["reasoning_chars"] > 3 * median:
                flags.append("THINK >3x median")
            if r.get("finish_reason") == "length":
                flags.append("LENGTH")
            if "error" in r:
                flags.append("ERROR " + cell(r["error"]))
            flagged += len(flags) > 0
            out.append("| %s | %s | %s | %s | %s |" % (cell(name), cell(final_text(r)), cell(r.get("finish_reason")),
                                                       cell(r.get("reasoning_chars")), ", ".join(flags)))
        out.append("")
    return "\n".join(out) + "\n", flagged


def review_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="research_run.py review", description="review sheet and blank verdict template")
    ap.add_argument("legs", nargs="+", metavar="NAME=RESULTS.json")
    ap.add_argument("--out", required=True, help="the review sheet (markdown)")
    ap.add_argument("--verdicts", required=True, help="the verdict template (TSV); not overwritten if it exists")
    args = ap.parse_args(argv)
    legs = parse_legs(args.legs)
    rows_by_leg, order = {}, []
    for name, path in legs:
        _, rows, ids = load_leg(path)
        rows_by_leg[name] = rows
        order += [i for i in ids if i not in order]
    text, flagged = review_text(legs, rows_by_leg, order)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"review sheet: {args.out} ({len(order)} questions, {len(legs)} legs, {flagged} leg answers flagged)")
    vpath = Path(args.verdicts)
    if vpath.exists():
        print(f"verdicts file exists, left as it is: {vpath}")
    else:
        lines = [TSV_HEADER] + [f"{qid}\t{name}\t\t" for qid in order for name, _ in legs
                                if qid in rows_by_leg[name]]
        vpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"blank verdict template: {vpath} (fill verdict with right, wrong or damaged)")
    return 0


def read_verdicts(paths: list[str], legs: list[str]) -> dict[tuple[str, str], str]:
    verdict: dict[tuple[str, str], str] = {}
    for p in paths:
        for n, line in enumerate(Path(p).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line == TSV_HEADER:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise SystemExit(f"{p}:{n}: expected id, leg, verdict, note")
            qid, leg, v = parts[0], parts[1], parts[2].strip()
            if leg not in legs:
                raise SystemExit(f"{p}:{n}: leg {leg!r} is not one of the legs given")
            if v not in ("",) + VERDICTS:
                raise SystemExit(f"{p}:{n}: verdict {v!r} is not right, wrong, damaged or blank")
            if not v:
                continue
            if verdict.get((qid, leg), v) != v:
                raise SystemExit(f"{p}:{n}: {qid} {leg} judged both {verdict[(qid, leg)]} and {v}")
            verdict[(qid, leg)] = v
    return verdict


def table_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="research_run.py table", description="per-question right/wrong table")
    ap.add_argument("legs", nargs="+", metavar="NAME=RESULTS.json")
    ap.add_argument("--verdicts", nargs="+", required=True, help="the filled verdict file(s)")
    ap.add_argument("--host", help="leg name of the host alone")
    ap.add_argument("--donor", help="leg name of the donor alone")
    ap.add_argument("--hybrid", help="leg name of the hybrid")
    args = ap.parse_args(argv)
    legs = parse_legs(args.legs)
    names = [n for n, _ in legs]
    for role in (args.host, args.donor, args.hybrid):
        if role and role not in names:
            raise SystemExit(f"role leg {role!r} is not one of the legs given")
    rows_by_leg, order, meta = {}, [], {}
    for name, path in legs:
        _, rows, ids = load_leg(path)
        rows_by_leg[name] = rows
        order += [i for i in ids if i not in order]
        for i in ids:
            meta.setdefault(i, rows[i])
    verdict = read_verdicts(args.verdicts, names)
    letter = {"right": "R", "wrong": "W", "damaged": "D"}

    def v(qid, leg):
        return verdict.get((qid, leg))

    def not_right(qid, leg):
        return v(qid, leg) in ("wrong", "damaged")

    print("question  category        split    " + " ".join("%-10s" % n for n in names))
    for qid in order:
        cells = " ".join("%-10s" % (letter.get(v(qid, n), "-") if qid in rows_by_leg[n] else "x") for n in names)
        print("%-9s %-15s %-8s %s" % (qid, str(meta[qid].get("category", "-"))[:15], meta[qid].get("split", "-"), cells))
    print("(R right, W wrong, D damaged, - not judged, x no row in that leg)")
    print()
    print("totals, right / judged [not judged]:")
    for n in names:
        parts = []
        for split in ("fit", "heldout", "all"):
            ids = [i for i in order if i in rows_by_leg[n] and (split == "all" or meta[i].get("split") == split)]
            judged = [i for i in ids if v(i, n)]
            right = sum(1 for i in judged if v(i, n) == "right")
            parts.append(f"{split} {right}/{len(judged)} [{len(ids) - len(judged)}]")
        print(f"  {n:<12} " + "   ".join(parts))
    print()

    def show(title, ids):
        print(f"{title}: {len(ids)}" + ("  " + " ".join(ids) if ids else ""))

    if args.donor and args.host:
        show("donor-win (donor right, host wrong or damaged)",
             [i for i in order if v(i, args.donor) == "right" and not_right(i, args.host)])
        show("control (host right and donor right)",
             [i for i in order if v(i, args.host) == "right" and v(i, args.donor) == "right"])
    if args.hybrid and args.host:
        show("disqualifying (host right, hybrid wrong or damaged)",
             [i for i in order if v(i, args.host) == "right" and not_right(i, args.hybrid)])
        show("hybrid-gain (host wrong or damaged, hybrid right)",
             [i for i in order if not_right(i, args.host) and v(i, args.hybrid) == "right"])
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "review":
        return review_main(argv[1:])
    if argv and argv[0] == "table":
        return table_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default=None)
    ap.add_argument("--doc", help="the shared document; without it each question is sent alone")
    ap.add_argument("--questions", help="a text file (one question per line) or JSON lines, see the top of this file")
    ap.add_argument("--n", type=int, default=0, help="only the first N questions (after --split)")
    ap.add_argument("--split", choices=("heldout", "fit", "all"), default="all",
                    help="run only the held-out half, the fit half, or all questions")
    ap.add_argument("--layout", choices=("split", "joined"), default="split")
    ap.add_argument("--prefix", choices=("on", "off"), default="on")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=128,
                    help="the cap for every question (a question's token_need raises it for that question)")
    ap.add_argument("--limit-chars", type=int, default=0, help="use only the first N characters of the document")
    ap.add_argument("--timeout", type=float, default=7200.0)
    ap.add_argument("--json", help="write the per-question results here")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"), help="compare two saved runs' answers and times")
    args = ap.parse_args(argv)
    if args.compare:
        return compare(*args.compare)
    if not args.questions:
        ap.error("--questions is needed")
    out = run(args)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 1 if any("error" in r for r in out["questions"]) else 0


if __name__ == "__main__":
    sys.exit(main())
