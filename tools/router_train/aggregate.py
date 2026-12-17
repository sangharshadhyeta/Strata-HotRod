"""Aggregates sweep.py results (results.jsonl): per setting, window and test part, the recall@N and placement miss rate of each method
as mean +- std over the (fold, seed) pairs, and the paired difference attention minus x-only on the same pairs.
Usage: /usr/bin/python3 tools/router_train/aggregate.py [results.jsonl] > table.txt"""
import json, sys
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "/mnt/nvme/strata-data/qdh/router/train/sweep/results.jsonl"
rows = [json.loads(l) for l in open(path)]
NS = ["8", "16", "32", "64"]


def ms(v):
    v = np.asarray(v, float)
    return "%.3f+-%.3f" % (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)


def main():
    settings = sorted({r["setting"] for r in rows})
    out = []
    for s in settings:
        for W in sorted({r["window"] for r in rows if r["setting"] == s}):
            sel = [r for r in rows if r["setting"] == s and r["window"] == W]
            for part in ("test_d5", "test_a1"):
                sel2 = [r for r in sel if part in r]
                if not sel2:
                    continue
                out.append("setting=%s window=%d part=%s pairs=%d (folds %s, seeds %s)" % (
                    s, W, part, len(sel2), sorted({r["fold"] for r in sel2}), sorted({r["seed"] for r in sel2})))
                out.append("  recall@N (mean+-std over pairs)")
                for nm in ("attn", "x_only", "freq", "own"):
                    out.append("    %-7s " % nm + "  ".join("R@%s %s" % (N, ms([r[part]["recall"][nm][N] for r in sel2])) for N in NS))
                diffs = {N: [r[part]["recall"]["attn"][N] - r[part]["recall"]["x_only"][N] for r in sel2] for N in NS}
                out.append("  paired attn - x_only: " + "  ".join("R@%s %s (attn>x in %d/%d)" % (
                    N, ms(diffs[N]), sum(d > 0 for d in diffs[N]), len(diffs[N])) for N in NS))
                out.append("  miss rate (placement; lower is better)")
                for nm in ("attn", "x_only", "freq", "own", "lru"):
                    out.append("    %-7s " % nm + "  ".join("miss@%s %s" % (N, ms([r[part]["miss"][nm][N] for r in sel2])) for N in NS))
                out.append("  beats own router and freq on unseen texts: attn R@16 vs own %s, vs freq %s" % (
                    ms([r[part]["recall"]["attn"]["16"] - r[part]["recall"]["own"]["16"] for r in sel2]),
                    ms([r[part]["recall"]["attn"]["16"] - r[part]["recall"]["freq"]["16"] for r in sel2])))
                out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
