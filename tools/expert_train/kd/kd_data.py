#!/usr/bin/env python3
"""Teacher-signal data for the expert trainer: the engine-side driver, the student plan, and the converter to kdtrain-v1.

Subcommands (run with CUDA_VISIBLE_DEVICES= ; the engine is started only by capture/record, through the scripts in this folder):
  tokcheck  --teacher G1 --student G2 --prompts P          the two GGUFs' tokenizers must give the same ids for every prompt
  answers   --config TEACHER_CFG --prompts P --out DIR     teacher engine, stdin `GEN <max_new> <ids>`; collects `T <id>` lines
  dump      --config TEACHER_CFG --answers DIR --out DIR   teacher engine with STRATA_LOGPOS=RUN.tsv, STRATA_LOGPOS_TOPK=64,
                                                           teacher-forced GEN 1 over prompt+answer (no sampling)
  plan      --answers DIR --batch-size N --out FILE       all prompts, in batches (the raw trace is per batch, see below)
  record    --config STUDENT_CFG --answers DIR --plan FILE --batch B --trace RAW.rtr2
                                                           student engine on batch B, prompt path, router trace on (GRAD)
  extract   --answers DIR --plan FILE --batch B --trace RAW.rtr2 --out DIR [--delete-trace]
                                                           keeps layer 39 only (X, R, inj, tok, ids, pos) per prompt as
                                                           student_<id>.npz; deletes the raw batch trace only after every
                                                           prompt of the batch is extracted and checked
  convert   --answers DIR --dump DIR --out DIR             RUN.tsv -> kdtrain-v1 npz per prompt (+ manifest.json)

Formats
  answers/answers.jsonl  one line per prompt: id, split, prompt_ids, answer_ids, stop (stop|length), full_ids = prompt+answer
  dump/RUN.tsv           engine STRATA_LOGPOS rows: pos, target id, logp(target), argmax, logp(argmax), argmax==target,
                         logp(<|im_end|>), logp(target w/o im_end), then 64 `id:logp` (natural log). Row t predicts token t+1.
  dump/RUN.tsv.seg.json  per prompt: first_line, end_line, prompt_len, full_len
  kdtrain-v1 (per prompt, npz): tokens int32 [n] (the verified next token), loss_mask uint8 [n] (1 on answer positions),
                         teacher_ids int32 [n, 64], teacher_logprobs float32 [n, 64] (teacher temperature 1, natural log)
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(TOOLS, "tools"))
sys.path.insert(0, os.path.join(TOOLS, "tools", "router_grad"))   # stage_a: the recording reader (iter_chunks)
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
IM_END_ID = 248046
TOPK = 64
ROW_BYTES = 254_000      # measured: grad1 recording 3,452,144,084 bytes / 13,560 prompt rows (all layers' prefill x + GRAD records)
KEPT_ROW_BYTES = 40_100  # kept per row after extract: X f32 [2048] + R f32 [4, 2048] + small arrays
N_EXPERT, N_EMBD, HC = 256, 2048, 4


def chat_text(prompt_content: str) -> str:
    return "%suser\n%s%s\n%sassistant\n" % (IM_START, prompt_content, IM_END, IM_START)


def prompt_ids(tok, row) -> list:
    return tok.encode(chat_text(row["messages"][0]["content"]), parse_special=True)


def load_prompts(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def cmd_tokcheck(a):
    import strata_tokenizer as st
    t = st.Tokenizer.from_gguf(a.teacher)
    s = st.Tokenizer.from_gguf(a.student)
    rows = load_prompts(a.prompts)
    bad = []
    for r in rows:
        ti, si = prompt_ids(t, r), prompt_ids(s, r)
        if ti != si:
            bad.append(r["id"])
    print("tokcheck: %d prompts, %d with different ids" % (len(rows), len(bad)))
    return 0 if not bad else 1


def engine_for(cfg_path, env_extra, prompt_path=True):
    """starts the engine from a config (as tools/quant_quality.py does); returns (proc, args). prompt_path: no --short-read."""
    import quant_quality as qq
    cfg = json.load(open(cfg_path, encoding="utf-8-sig"))
    env = dict(os.environ)
    env.update(cfg.get("env", {}))
    env.update(qq.FIXED_ENV)
    env.update(env_extra)
    args = qq.engine_args(cfg, False, 1024)
    if prompt_path:
        k = args.index("--short-read")
        del args[k:k + 2]
        args[args.index("--prefill") + 1] = "auto"
    if cfg.get("lib_dirs"):
        env["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"] + [env.get("LD_LIBRARY_PATH", "")])
    import subprocess as sp
    p = sp.Popen(args, stdin=sp.PIPE, stdout=sp.PIPE, stderr=open(os.path.join(env_extra.get("KD_LOG_DIR", "/tmp"), "engine.stderr"), "w"),
                 text=True, cwd=cfg.get("cwd"), env=env, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"):
            return p, args
    raise SystemExit("the engine ended before READY (exit %s)" % p.wait())


def gen(p, max_new, ids):
    """GEN <max_new> <ids>: returns (generated ids, the DONE line)"""
    p.stdin.write("GEN %d %s\n" % (max_new, ",".join(map(str, ids))))
    p.stdin.flush()
    out = []
    for line in p.stdout:
        if line.startswith("T "):
            out.append(int(line.split()[1]))
        elif line.startswith(("DONE", "ERR", "BDONE")):
            return out, line.strip()
    raise SystemExit("engine closed stdout")


def cmd_answers(a):
    import strata_tokenizer as st
    tok = st.Tokenizer.from_gguf(a.tokenizer)
    rows = load_prompts(a.prompts)
    os.makedirs(a.out, exist_ok=True)
    env_extra = {"KD_LOG_DIR": a.out}
    p, _ = engine_for(a.config, env_extra)
    with open(os.path.join(a.out, "answers.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            pi = prompt_ids(tok, r)
            ans, done = gen(p, a.max_new, pi)
            fields = done.split()          # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> ...
            stop = fields[5] if len(fields) > 5 else "unknown"
            if stop == "stop" and (not ans or ans[-1] != IM_END_ID):   # the stop token is not emitted by the engine
                ans = ans + [IM_END_ID]          # the end-of-turn token is part of the target text
            f.write(json.dumps(dict(id=r["id"], split=r["split"], prompt_ids=pi, answer_ids=ans, stop=stop, done=done,
                                    full_ids=pi + ans)) + "\n")
            f.flush()
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=600)
    print("answers written to", os.path.join(a.out, "answers.jsonl"))
    return 0


def read_answers(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def cmd_dump(a):
    rows = read_answers(os.path.join(a.answers, "answers.jsonl"))
    os.makedirs(a.out, exist_ok=True)
    run = os.path.abspath(os.path.join(a.out, "RUN.tsv"))
    if os.path.exists(run):
        raise SystemExit("%s exists: move it aside first (nothing is deleted here)" % run)
    env_extra = {"STRATA_LOGPOS": run, "STRATA_LOGPOS_TOPK": str(TOPK), "KD_LOG_DIR": a.out}
    p, _ = engine_for(a.config, env_extra)
    seg = []
    first = 0
    for r in rows:
        ids = r["full_ids"]
        gen(p, 1, ids)
        with open(run) as f:
            n_lines = sum(1 for _ in f)
        seg.append(dict(id=r["id"], first_line=first, end_line=n_lines, prompt_len=len(r["prompt_ids"]), full_len=len(ids)))
        first = n_lines
        if n_lines - seg[-1]["first_line"] < len(ids) - 1:
            p.kill()
            raise SystemExit("%s: %d rows for %d tokens (the prompt took a path that does not write logpos)" % (
                r["id"], n_lines - seg[-1]["first_line"], len(ids) - 1))
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=600)
    with open(run + ".seg.json", "w") as f:
        json.dump(dict(segments=seg, topk=TOPK), f, indent=1)
    print("dump: %d prompts, %d rows" % (len(seg), first))
    return 0


def cmd_plan(a):
    rows = read_answers(os.path.join(a.answers, "answers.jsonl"))
    ids = [r["id"] for r in rows]
    batches = [ids[i:i + a.batch_size] for i in range(0, len(ids), a.batch_size)]
    rows_by = {r["id"]: len(r["full_ids"]) - 1 for r in rows}
    per = [sum(rows_by[i] for i in b) for b in batches]
    with open(a.out, "w") as f:
        json.dump(dict(batch_size=a.batch_size, batches=batches, rows_per_batch=per,
                       raw_bytes_per_batch_max=max(per) * ROW_BYTES, kept_bytes_total=sum(per) * KEPT_ROW_BYTES,
                       kept_row_bytes=KEPT_ROW_BYTES, raw_row_bytes=ROW_BYTES), f, indent=1)
    print("plan: %d prompts in %d batches; %d rows; kept about %.2f GB; largest raw batch about %.2f GB" % (
        len(ids), len(batches), sum(per), sum(per) * KEPT_ROW_BYTES / 1e9, max(per) * ROW_BYTES / 1e9))
    return 0


def cmd_record(a):
    rows = {r["id"]: r for r in read_answers(os.path.join(a.answers, "answers.jsonl"))}
    plan = json.load(open(a.plan))
    ids = plan["batches"][a.batch]
    os.makedirs(os.path.dirname(os.path.abspath(a.trace)), exist_ok=True)
    trace = os.path.abspath(a.trace)
    if os.path.exists(trace):
        raise SystemExit("%s exists: move it aside first" % trace)
    env_extra = {"STRATA_ROUTER_TRACE": trace, "STRATA_ROUTER_TRACE_PREFILL": "1", "STRATA_ROUTER_TRACE_PREFILL_EVERY": "1",
                 "STRATA_ROUTER_TRACE_GRAD": "1", "KD_LOG_DIR": os.path.dirname(trace)}
    p, _ = engine_for(a.config, env_extra)
    for pid in ids:
        gen(p, 1, rows[pid]["full_ids"])
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=600)
    print("record: batch %d, %d prompts, trace %d bytes" % (a.batch, len(ids), os.path.getsize(trace)))
    return 0


def cmd_extract(a):
    import stage_a as sa
    rows = {r["id"]: r for r in read_answers(os.path.join(a.answers, "answers.jsonl"))}
    ids = json.load(open(a.plan))["batches"][a.batch]
    os.makedirs(a.out, exist_ok=True)
    order = []              # the requests of the trace in file order (the k-th distinct request is the k-th prompt of the batch)
    got = {}
    for ch in sa.iter_chunks(a.trace, N_EMBD, HC, N_EXPERT):
        if ch.request not in got:
            order.append(ch.request)
            got[ch.request] = ch
    if len(order) != len(ids):
        raise SystemExit("batch %d: %d requests in the trace for %d prompts; trace kept" % (a.batch, len(order), len(ids)))
    for k, pid in enumerate(ids):
        ch = got[order[k]]
        want = len(rows[pid]["full_ids"]) - 1
        if ch.n != want or not bool(ch.has_x.all()):
            raise SystemExit("%s: %d rows (want %d) or rows without x; trace kept" % (pid, ch.n, want))
        np.savez(os.path.join(a.out, "student_%s.npz" % pid), X=ch.X.astype(np.float32), R=ch.R.astype(np.float32),
                 inj=ch.inj.astype(np.float32), tok=ch.tok.astype(np.int32), ids=ch.ids.astype(np.int32),
                 pos=ch.pos.astype(np.int32), request=np.int64(order[k]))
    print("extract: batch %d, %d prompts kept (layer %d only)" % (a.batch, len(ids), 39))
    if a.delete_trace:
        os.remove(a.trace)
        print("raw batch trace deleted: %s" % a.trace)
    return 0


def cmd_convert(a):
    rows = {r["id"]: r for r in read_answers(os.path.join(a.answers, "answers.jsonl"))}
    run = os.path.join(a.dump, "RUN.tsv")
    seg = json.load(open(run + ".seg.json"))["segments"]
    lines = open(run).read().splitlines()
    os.makedirs(a.out, exist_ok=True)
    man = []
    for s in seg:
        r = rows[s["id"]]
        body = lines[s["first_line"]:s["end_line"]]
        n = len(body)
        tok = np.zeros(n, np.int32)
        mask = np.zeros(n, np.uint8)
        tid = np.full((n, TOPK), -1, np.int32)
        tlp = np.zeros((n, TOPK), np.float32)
        for t, line in enumerate(body):
            fld = line.split("\t")
            pos = int(fld[0])
            if pos != t:
                raise SystemExit("%s: row %d has pos %d" % (s["id"], t, pos))
            tok[t] = int(fld[1])
            mask[t] = 1 if (pos + 1) >= s["prompt_len"] else 0          # the target is an answer token
            pairs = fld[8:8 + TOPK]
            for k, pr in enumerate(pairs):
                i, _, lp = pr.partition(":")
                tid[t, k] = int(i)
                tlp[t, k] = float(lp)
        if int(tok[-1]) != r["full_ids"][-1] or int(tok[0]) != r["full_ids"][1]:
            raise SystemExit("%s: dump targets do not match the answer ids" % s["id"])
        path = os.path.join(a.out, "%s.npz" % s["id"])
        np.savez(path, tokens=tok, loss_mask=mask, teacher_ids=tid, teacher_logprobs=tlp)
        man.append(dict(id=s["id"], split=r["split"], rows=n, scored=int(mask.sum()), file=os.path.basename(path)))
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(dict(format="kdtrain-v1", topk=TOPK, texts=man), f, indent=1)
    print("convert: %d prompts -> %s" % (len(man), a.out))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("tokcheck")
    c.add_argument("--teacher", required=True)
    c.add_argument("--student", required=True)
    c.add_argument("--prompts", required=True)
    c = sub.add_parser("answers")
    c.add_argument("--config", required=True)
    c.add_argument("--tokenizer", required=True, help="the teacher GGUF (its tokenizer builds the prompt ids)")
    c.add_argument("--prompts", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--max-new", type=int, default=64)
    c = sub.add_parser("dump")
    c.add_argument("--config", required=True)
    c.add_argument("--answers", required=True)
    c.add_argument("--out", required=True)
    c = sub.add_parser("plan")
    c.add_argument("--answers", required=True)
    c.add_argument("--batch-size", type=int, default=12)
    c.add_argument("--out", required=True)
    c = sub.add_parser("record")
    c.add_argument("--config", required=True)
    c.add_argument("--answers", required=True)
    c.add_argument("--plan", required=True)
    c.add_argument("--batch", type=int, required=True)
    c.add_argument("--trace", required=True)
    c = sub.add_parser("extract")
    c.add_argument("--answers", required=True)
    c.add_argument("--plan", required=True)
    c.add_argument("--batch", type=int, required=True)
    c.add_argument("--trace", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--delete-trace", action="store_true")
    c = sub.add_parser("convert")
    c.add_argument("--answers", required=True)
    c.add_argument("--dump", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fn = {"tokcheck": cmd_tokcheck, "answers": cmd_answers, "dump": cmd_dump, "plan": cmd_plan, "record": cmd_record,
          "extract": cmd_extract, "convert": cmd_convert}[a.cmd]
    return fn(a)


if __name__ == "__main__":
    sys.exit(main())
