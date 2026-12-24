#!/usr/bin/env python3
"""loop_pairs.py - loops as training pairs: the duo's step records turned into preference pairs (DESIGN-living-model §7.1).

In the duo's step flow, when a loop is detected the trigger trims qwen's part-1 generation back to the last good point
(trigger.trimmed.to_chars; prefix_used == qwen_part1[:to_chars] in every record) and hands off to the donor.  The looped
tail that got cut is the **rejected** answer; what got the work moving after the hand-off (qwen_part2, resumed after
the donor) is the **preferred** one.  That is a preference pair in the §7.1 sense - chosen and rejected answer to the
same context - taken from the system's own loop work, without asking the user anything (PLAN-living-model, "Ideas to
try later", idea 1).

A step counts as "had a removed loop" when loop_removed_chars is non-empty or trigger.fired is truthy.  For those:

    rejected  = texts.qwen_part1[trigger.trimmed.to_chars:]   (the looped tail that was cut)
    preferred = texts.qwen_part2                              (what moved the work on after the hand-off)
    context   = texts.donor_full                              (what the donor said before the hand-off)

Every pair is written with reviewed:false - each pair is read by hand before it is used (the plan's own rule).

Output: JSONL, one pair per line: seq, file, rejected, preferred, donor_full, reviewed, plus the trace fields
(loop_removed_chars, trimmed) so a hand-reader can see what was cut.  Pure stdlib, one record in memory at a time
(RAM cap 2 GB), no network, no engine - offline over the step records, safe while 8095 serves.

usage: python3 loop_pairs.py [--records DIR] [--out FILE] [--log FILE]
"""
import argparse, glob, json, os, sys
from datetime import datetime

DEFAULT_RECORDS = "/root/.claude/jobs/743230e4/tmp/seq_step/records"
DEFAULT_OUT = "/root/.claude/jobs/743230e4/tmp/seq_step/loop_pairs.jsonl"
DEFAULT_LOG = "/root/.claude/jobs/743230e4/tmp/loop_pairs_24dec.log"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", default=DEFAULT_RECORDS, help="dir of step_*.json (default %(default)s)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output JSONL (default %(default)s)")
    ap.add_argument("--log", default=DEFAULT_LOG, help="log file (default %(default)s)")
    args = ap.parse_args()

    logf = open(args.log, "a", buffering=1)

    def log(msg):
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        logf.write(line + "\n")
        print(line)

    files = sorted(glob.glob(os.path.join(args.records, "step_*.json")),
                   key=lambda p: int(os.path.basename(p)[5:-5]) if os.path.basename(p)[5:-5].isdigit() else 0)
    if not files:
        log(f"no step_*.json under {args.records} - nothing to do")
        return 1

    n_scan = n_loop = n_pairs = 0
    n_no_text = n_no_trim = n_empty_tail = n_empty_pref = n_len_mismatch = 0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for path in files:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            n_scan += 1
            seq = d.get("seq")
            lrc = d.get("loop_removed_chars") or []
            trigger = d.get("trigger") or {}
            fired = trigger.get("fired")
            if not lrc and not fired:
                continue
            n_loop += 1
            tag = f"seq {seq} ({os.path.basename(path)})"
            texts = d.get("texts")
            if not texts:
                n_no_text += 1
                log(f"skip {tag}: loop removed but no texts (loop_removed_chars={lrc}, fired={fired})")
                continue
            trimmed = trigger.get("trimmed") or {}
            to_chars = trimmed.get("to_chars")
            if to_chars is None:
                n_no_trim += 1
                log(f"skip {tag}: loop removed but trigger.trimmed.to_chars missing")
                continue
            q1 = texts.get("qwen_part1") or ""
            rejected = q1[to_chars:]
            if not rejected.strip():
                n_empty_tail += 1
                log(f"skip {tag}: qwen_part1[{to_chars}:] is empty - nothing looped to reject")
                continue
            if len(q1) != trimmed.get("from_chars"):
                n_len_mismatch += 1
                log(f"warn {tag}: len(qwen_part1)={len(q1)} != trigger.trimmed.from_chars={trimmed.get('from_chars')}")
            preferred = texts.get("qwen_part2") or ""
            if not preferred.strip():
                n_empty_pref += 1
                log(f"warn {tag}: qwen_part2 is empty - preferred side carries nothing; read by hand before use")
            pair = {
                "seq": seq,
                "file": os.path.basename(path),
                "rejected": rejected,
                "preferred": preferred,
                "donor_full": texts.get("donor_full") or "",
                "reviewed": False,
                "loop_removed_chars": lrc,
                "trimmed": trimmed,
            }
            out.write(json.dumps(pair, ensure_ascii=False) + "\n")
            n_pairs += 1

    log(f"scanned {n_scan} step records, {n_loop} with a removed loop, wrote {n_pairs} pairs to {args.out}")
    log(f"skipped: {n_no_text} no texts, {n_no_trim} no trimmed.to_chars, {n_empty_tail} empty looped tail; "
        f"warnings: {n_empty_pref} empty preferred, {n_len_mismatch} from_chars mismatch")
    log("all pairs reviewed:false - each must be read by hand before use (PLAN-living-model, ideas to try later)")
    logf.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())