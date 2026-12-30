import sys, hashlib
sys.path.insert(0, "/home/Projects/hotrod/Strata-q4/tools")
import quant_quality as Q

O = sys.argv[1]
REF = "/mnt/nvme/strata-data/qdh/lora_test/arms/L_off/run.tsv"   # the no-adapter run of the same build (test 1)


def hf(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()[:12]


def stats(pa, pb):
    ra, rb = Q.read_run(pa), Q.read_run(pb)
    n = 0
    d = 0.0
    mx = 0.0
    for seg in ra:
        for pos, (t, lp, _, _) in ra[seg].items():
            if pos in rb[seg]:
                x = abs(rb[seg][pos][1] - lp)
                n += 1
                d += x
                mx = max(mx, x)
    return n, d / max(n, 1), mx


pa, pg = f"{O}/arms/R_peft/run.tsv", f"{O}/arms/R_gguf/run.tsv"
print("no adapter:", hf(REF), " R_peft:", hf(pa), " R_gguf:", hf(pg))
for name, p in (("PEFT", pa), ("GGUF", pg)):
    n, m, mx = stats(REF, p)
    print(f"{name} vs no adapter: positions {n}  mean|dlogp| {m:.6f}  max {mx:.5f}")
print("PEFT vs GGUF byte-identical:", hf(pa) == hf(pg))
