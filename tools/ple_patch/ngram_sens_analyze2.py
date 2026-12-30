#!/usr/bin/env python3
import json, sys, pathlib, statistics as st
O = pathlib.Path(sys.argv[1])
def load(name):
    p = O / "arms" / name / "run.tsv"
    lines = p.read_text().splitlines()
    seg = json.loads(pathlib.Path(str(p) + ".seg.json").read_text())["segments"]
    return lines, seg
def cols(line):
    f = line.split("\t") if "\t" in line else line.split()
    return int(f[2].split(":")[0]) if False else (float(f[2]), int(f[3]))
rows = {}   # (seg,pos) -> 16 rows
for l in (O / "rows_all.txt").read_text().splitlines():
    f = l.split(); rows[(f[0], int(f[1]))] = list(map(int, f[2:]))
chosen = [(l.split()[0], int(l.split()[1])) for l in (O / "positions.txt").read_text().splitlines()]
patched = set(r for c in chosen for r in rows[c])
bigram_rows = set(r for c in chosen for r in rows[c][:8]); trigram_rows = set(r for c in chosen for r in rows[c][8:])
base_lines, seg = load("base")
out = []
def say(s): out.append(s); print(s)
el, _ = load("empty")
say(f"empty patch vs no flag: {sum(a == b for a, b in zip(base_lines, el))} of {len(base_lines)} lines byte-identical")
say(f"patched rows: {len(patched)} ({len(bigram_rows)} bigram-head rows, {len(trigram_rows)} trigram-head rows) from {len(chosen)} chosen positions")
# which positions read a patched row
aff, aff_tri = {}, {}
n_all = 0
for s in seg:
    n = s["end_line"] - s["first_line"]
    for i in range(n):
        r = rows[(s["name"], i)]
        aff[(s["name"], i)] = any(x in patched for x in r)
        aff_tri[(s["name"], i)] = any(x in trigram_rows for x in r[8:])
        n_all += 1
say(f"positions reading at least one patched row: {sum(aff.values())} of {n_all} ({100*sum(aff.values())/n_all:.1f}%); reading a patched TRIGRAM row: {sum(aff_tri.values())} ({100*sum(aff_tri.values())/n_all:.1f}%)")
say("")
hdr = f"{'arm':>7} | {'causal (before 1st read of a patched row)':>42} | {'positions reading a patched row: n, mean dlogp, mean|d|, p90|d|, max|d|, argmax flips':<86} | {'others, after the 1st: mean|d|, flips'}"
say(hdr)
def pct(x, q): x = sorted(x); return x[int(q * (len(x) - 1))] if x else float("nan")
for arm in ("s0.03", "s0.3", "s3.0"):
    L, _ = load(arm)
    nz = tot = 0; A = []; Aflip = 0; Tri = []; Tflip = 0; Ch = []; Chflip = 0; Oth = []; Oflip = 0
    chset = set(chosen)
    for s in seg:
        nm = s["name"]; n = s["end_line"] - s["first_line"]
        jmin = min((i for i in range(n) if aff[(nm, i)]), default=n)
        for i in range(n):
            lb, ab = cols(base_lines[s["first_line"] + i]); la, aa = cols(L[s["first_line"] + i])
            d = la - lb
            if i < jmin: tot += 1; nz += (d != 0.0)
            if aff[(nm, i)]:
                A.append(d); Aflip += (aa != ab)
                if aff_tri[(nm, i)]: Tri.append(d); Tflip += (aa != ab)
                if (nm, i) in chset: Ch.append(d); Chflip += (aa != ab)
            elif i > jmin:
                Oth.append(abs(d)); Oflip += (aa != ab)
    m = lambda x: sum(x) / len(x) if x else float("nan")
    ab = [abs(x) for x in A]
    say(f"{arm:>7} | {nz:>4} nonzero of {tot:<5} {'PASS' if nz == 0 else 'FAIL':<28} | n={len(A):<4} {m(A):>+8.4f} {m(ab):>7.4f} {pct(ab,.9):>7.4f} {max(ab):>7.3f}  flips {Aflip}/{len(A)}  | {m(Oth):.5f}, {Oflip}/{len(Oth)}")
    say(f"{'':>7} |   of those: reading a patched trigram row n={len(Tri)} mean|d|={m([abs(x) for x in Tri]):.4f} flips {Tflip}; the 75 chosen positions n={len(Ch)} mean|d|={m([abs(x) for x in Ch]):.4f} max {max([abs(x) for x in Ch] or [0]):.3f} flips {Chflip}")
(O / "summary2.txt").write_text("\n".join(out) + "\n")
