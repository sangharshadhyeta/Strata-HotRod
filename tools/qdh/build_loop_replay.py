#!/usr/bin/env python3
"""Baby step 26: the looping replay file for the layers 12-27 recordings.

The looping text is the duo's baby-step-8 loop records (tools/capture/loop_pairs.py over the duo's step records):
each pair's "rejected" is the LOOPED tail the trigger cut, and "donor_full" is the donor's context before that tail.
The prompt per recording is donor_full + "\n" + rejected (context then loop tail), so both engines read the same text
and the trace covers the looping stretch.

Pairs are taken in file order (the extractor's seq order) until the token estimate reaches --target-tokens, so the
dense traces stay a sane size (the plan: ~40 pairs / ~37K tokens).  The estimate is chars / CHARS_PER_TOKEN.

Usage:
  /usr/bin/python3 tools/qdh/build_loop_replay.py \
      --pairs /root/.claude/jobs/743230e4/tmp/seq_step/loop_pairs.jsonl \
      --out /mnt/nvme/qdh_hetero/loop_replay.jsonl --target-tokens 38000
Output: JSON lines {"id", "source", "messages": [{"role": "user", "content": ...}]} - record_pair.py replay's format.
"""
import argparse
import json

CHARS_PER_TOKEN = 3.6   # the estimate record_pair.py uses when no tokenizer is importable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-tokens", type=int, default=38000)
    ap.add_argument("--max-pairs", type=int, default=0)
    args = ap.parse_args()

    rows, total = [], 0
    with open(args.pairs, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            d = json.loads(ln)
            content = d["donor_full"] + "\n" + d["rejected"]
            n = len(content) / CHARS_PER_TOKEN
            if total + n > args.target_tokens and rows:
                break
            rows.append({"id": "loop%03d" % d["seq"], "source": "loop_pairs:%d" % d["seq"],
                         "messages": [{"role": "user", "content": content}]})
            total += len(content)
            if args.max_pairs and len(rows) >= args.max_pairs:
                break
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = [len(r["messages"][0]["content"]) for r in rows]
    print("%d pairs, ~%d tokens (chars %d..%d, median %d) -> %s" % (
        len(rows), total, min(lens), max(lens), sorted(lens)[len(lens) // 2], args.out))


if __name__ == "__main__":
    main()