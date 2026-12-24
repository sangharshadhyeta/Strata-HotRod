#!/usr/bin/env python3
"""loop_pairs_digest.py - hand-reading digest for loop_pairs.py's preference pairs (PLAN-living-model, baby step 8).

loop_pairs.py turns the duo's looped turns into DESIGN-living-model 7.1 preference pairs (rejected = the looped
tail the trigger cut, preferred = what got the work moving after the hand-off) and writes them to a JSONL file.
Reading 109 pairs from raw JSONL is painful, so this tool turns that file into one markdown section per pair,
in seq order, for the owner's hand-read pass:

    ## seq N - <file>
    - [ ] reviewed            <- check it by hand once the pair is read
    rejected and preferred in fenced blocks, donor_full (the context) truncated to its first 400 chars,
    and a one-line stat (loop_removed_chars, trimmed.to_chars).

The header says how many pairs there are and how many are reviewed so far.  Re-running the tool over an
existing digest re-reads that digest first, so checked boxes carry over: the hand-reader's progress survives
a re-run (the pairs file grows with the duo's traffic, and the tool is re-runnable as it grows).

Rule: a pair is used for training only after its `reviewed` box is checked.

Pure stdlib, offline, no engine, no port 8095, one pair in memory at a time (RAM cap 2 GB).

usage: python3 loop_pairs_digest.py [--pairs FILE] [--out FILE] [--log FILE]
"""
import argparse, json, os, re, sys
from datetime import datetime

DEFAULT_PAIRS = "/root/.claude/jobs/743230e4/tmp/seq_step/loop_pairs.jsonl"
DEFAULT_OUT = "/root/.claude/jobs/743230e4/tmp/seq_step/loop_pairs_digest.md"
DEFAULT_LOG = "/root/.claude/jobs/743230e4/tmp/loop_pairs_digest_24dec.log"

DONOR_CONTEXT_CHARS = 400

SECTION_RE = re.compile(r"^##\s+seq\s+(\d+)\b")
BOX_RE = re.compile(r"^-\s*\[( |x)\]\s*reviewed", re.IGNORECASE)


def read_checked(out_path):
    """seq -> True when the existing digest has that pair's reviewed box checked (empty when the digest is new)."""
    checked = {}
    if not os.path.exists(out_path):
        return checked
    cur = None
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            m = SECTION_RE.match(line)
            if m:
                cur = int(m.group(1))
                continue
            m = BOX_RE.match(line)
            if m and cur is not None:
                checked[cur] = m.group(1).lower() == "x"
    return checked


def fence(text):
    """A fence longer than any backtick run inside the text, so the block never closes early."""
    n = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, n + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", default=DEFAULT_PAIRS, help="loop_pairs.py output JSONL (default %(default)s)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="markdown digest to write (default %(default)s)")
    ap.add_argument("--log", default=DEFAULT_LOG, help="log file (default %(default)s)")
    args = ap.parse_args()

    logf = open(args.log, "a", buffering=1)

    def log(msg):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        logf.write(line + "\n")
        print(line)

    if not os.path.exists(args.pairs):
        log(f"no pairs file at {args.pairs} - nothing to do")
        return 1

    pairs = []
    with open(args.pairs, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                pairs.append(json.loads(line))
            except json.JSONDecodeError as e:
                log(f"warn {args.pairs} line {i}: bad JSON ({e}) - skipped")

    if not pairs:
        log(f"{args.pairs} holds no pairs - nothing to do")
        return 1
    pairs.sort(key=lambda d: d.get("seq") or 0)

    checked = read_checked(args.out)
    n_checked = sum(1 for d in pairs if checked.get(d.get("seq")))
    if n_checked:
        log(f"re-read {args.out}: {n_checked} of {len(pairs)} pairs already reviewed - checked boxes carried over")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(args.out, "w", encoding="utf-8") as out:
        out.write("# Loop pairs - hand-reading digest\n\n")
        out.write(f"Source: `{args.pairs}` - {len(pairs)} pairs "
                  f"(seq {pairs[0].get('seq')}..{pairs[-1].get('seq')}), generated {now} "
                  f"by `tools/capture/loop_pairs_digest.py`.\n\n")
        out.write(f"**{n_checked} of {len(pairs)} pairs reviewed so far** (checked boxes counted from this "
                  f"file when it is re-read).\n\n")
        out.write("Rule: a pair is used for training only after its `reviewed` box is checked.\n\n")
        for d in pairs:
            seq = d.get("seq")
            f = d.get("file") or "?"
            rejected = d.get("rejected") or ""
            preferred = d.get("preferred") or ""
            donor = d.get("donor_full") or ""
            trimmed = d.get("trimmed") or {}
            lrc = d.get("loop_removed_chars") or []
            box = "x" if checked.get(seq) else " "
            out.write(f"## seq {seq} - {f}\n\n")
            out.write(f"- [{box}] reviewed\n\n")
            out.write(f"**rejected** - the looped tail that was cut "
                      f"(`qwen_part1[{trimmed.get('to_chars')}:]`, {len(rejected)} chars):\n\n")
            fx = fence(rejected)
            out.write(f"{fx}text\n{rejected}\n{fx}\n\n")
            out.write(f"**preferred** - what got the work moving after the hand-off "
                      f"(`qwen_part2`, {len(preferred)} chars):\n\n")
            fx = fence(preferred)
            out.write(f"{fx}text\n{preferred}\n{fx}\n\n")
            if not preferred.strip():
                out.write("*(preferred is empty - flagged by loop_pairs.py; read by hand before use)*\n\n")
            out.write(f"**context** - `donor_full`, first {DONOR_CONTEXT_CHARS} chars:\n\n")
            shown = donor[:DONOR_CONTEXT_CHARS]
            fx = fence(shown)
            out.write(f"{fx}text\n{shown}\n{fx}\n\n")
            if len(donor) > DONOR_CONTEXT_CHARS:
                out.write(f"*(donor_full continues: {len(donor)} chars total)*\n\n")
            out.write(f"stat: loop_removed_chars={lrc}, trimmed.to_chars={trimmed.get('to_chars')}\n\n")

    log(f"wrote {len(pairs)} sections to {args.out} ({n_checked} reviewed so far)")
    logf.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())