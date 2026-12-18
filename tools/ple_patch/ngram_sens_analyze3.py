#!/usr/bin/env python3
"""Controls: zero-valued patch, 1e-4 patch, 5-position patch.  Usage: analyze3.py OUTDIR"""
import json, sys, pathlib
O = pathlib.Path(sys.argv[1])
def load(name):
    p = O / "arms" / name / "run.tsv"
    return p.read_text().splitlines(), json.loads(pathlib.Path(str(p) + ".seg.json").read_text())["segments"]
def col(l):
    f = l.split("\t") if "\t" in l else l.split(); return float(f[2]), int(f[3])
rows = {}
for l in (O / "rows_all.txt").read_text().splitlines():
    f = l.split(); rows[(f[0], int(f[1]))] = list(map(int, f[2:]))
B, seg = load("base")
m = lambda x: sum(x) / len(x) if x else float("nan")
for arm, posfile in (("zero", "pos_zero.txt"), ("s1e-4", "pos_1e-4.txt"), ("five", "pos_five.txt")):
    if not (O / "arms" / arm / "run.tsv.seg.json").exists(): print(arm, "missing"); continue
    L, _ = load(arm)
    chosen = [(l.split()[0], int(l.split()[1])) for l in (O / posfile).read_text().splitlines()]
    patched = set(r for c in chosen for r in rows[c])
    same = sum(a == b for a, b in zip(B, L))
    A = []; Aflip = 0; Oth = []; Oflip = 0; nz = tot = 0; Anum = 0
    for s in seg:
        nm = s["name"]; n = s["end_line"] - s["first_line"]
        aff = [any(x in patched for x in rows[(nm, i)]) for i in range(n)]
        jmin = min((i for i in range(n) if aff[i]), default=n)
        for i in range(n):
            lb, ab = col(B[s["first_line"] + i]); la, aa = col(L[s["first_line"] + i]); d = la - lb
            if i < jmin: tot += 1; nz += (d != 0)
            if aff[i]: A.append(abs(d)); Aflip += (aa != ab)
            elif i > jmin: Oth.append(abs(d)); Oflip += (aa != ab)
    print(f"{arm:>6}: result lines identical to no-patch run {same}/{len(B)} | before the first read of a patched row: {nz} changed of {tot} | "
          f"positions reading a patched row n={len(A)}: mean|d|={m(A):.4f} flips {Aflip} | later others n={len(Oth)}: mean|d|={m(Oth):.5f} flips {Oflip}")
