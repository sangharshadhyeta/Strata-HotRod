"""Verifiable questions for the outcome trainer: five generated families (exact answers computed by Python), the three splits,
and the panel's five hard items for the TEST split.

Families (the panel's d081-d133 shapes):
  bigint_mul_add   a * b + c - base^k                         (panel d081)
  digit_sum_pow    sum of the decimal digits of base^n         (panel d082)
  bit_count_pow    number of 1 bits in base^n                  (panel d083)
  modpow           a^(10^k) mod m, m prime                     (panel d091)
  lcg_parity       how many of x1..xN are even, x(k+1) = a x(k) mod m   (panel d133)
  divisor_product  the product of all divisors of n            (panel d089; the TEST split's "d089-style" items)

SPLITS (disjoint by seed range and by prompt; checked by check_disjoint):
  TRAIN        generated, seeds 1000+i, K = train_k (default 8): the trainer's population is scored here.
  VALIDATION   generated, block b = seeds 2000 + 100 b + i: a FRESH block for each acceptance check (never reused).
  TEST         the panel's five hard items (d081 d082 d083 d091 d133, verbatim from panel.jsonl) plus 8 generated
               divisor_product items (seeds 3000+i).  Used once, at the end, for the report: never for choosing.
d089 itself is NOT in TEST: it was used in earlier experiments (RESULTS-d089-rep10-15dec.md).
Answers are plain integers as strings.

LEVELS.  'hard' is the panel's size (the 10-minute regime: the host alone needs 13K-48K tokens, 2-7 min at 110 tok/s).
'cheap' is a curriculum for a short question cap (120-180 s = 13K-20K tokens at 110 tok/s): smaller operands and
exponents in the same families, aimed at 3K-10K tokens of host-alone thinking.  The cheap sizes are NOT measured yet:
calibrate.py gives the probe set and the rule for choosing sizes from the host-alone token counts; the trainer's
baseline checks the solve rate on the set it actually runs.  TEST always uses the hard level and the 600 s cap.
"""
import json
import os
import random

SUFFIX = "\n\nReply with the final answer only, on the last line, in the form: ANSWER: <answer>"
PANEL = "/home/Projects/hotrod/Strata-qdh-stage/data/qdh_panel/panel.jsonl"
PANEL_HARD5 = ["d081", "d082", "d083", "d091", "d133"]
FAMILIES = ["bigint_mul_add", "digit_sum_pow", "bit_count_pow", "modpow", "lcg_parity", "divisor_product"]
TRAIN_FAMILIES = FAMILIES[:5]          # TRAIN and VALIDATION use the five families; divisor_product is TEST-only


def _is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def _divisors(n):
    out = []
    i = 1
    while i * i <= n:
        if n % i == 0:
            out.append(i)
            if i != n // i:
                out.append(n // i)
        i += 1
    return sorted(out)


def gen_bigint_mul_add(seed, cheap=False):
    r = random.Random(seed)
    if cheap:
        a, b = r.randrange(10 ** 5, 10 ** 7), r.randrange(10 ** 2, 10 ** 4)
        c = 10 ** r.randint(3, 5)
        base, k = 3, r.randint(6, 10)
    else:
        a = r.randrange(10 ** 15, 10 ** 18)
        b = r.randrange(10 ** 7, 10 ** 9)
        c = 10 ** r.randint(10, 13)
        base, k = 7, r.randint(20, 30)
    ans = a * b + c - base ** k
    return "Compute exactly: %d * %d + %d - %d to the power %d. Give the integer." % (a, b, c, base, k), str(ans)


def gen_digit_sum_pow(seed, cheap=False):
    r = random.Random(seed)
    base, n = r.choice([2, 3, 5, 7]), (r.randint(20, 60) if cheap else r.randint(150, 400))
    ans = sum(int(ch) for ch in str(base ** n))
    return "What is the sum of the decimal digits of %d to the power %d?" % (base, n), str(ans)


def gen_bit_count_pow(seed, cheap=False):
    r = random.Random(seed)
    base, n = r.choice([3, 5, 6, 7]), (r.randint(15, 45) if cheap else r.randint(60, 200))
    ans = bin(base ** n).count("1")
    return "How many 1 bits are there in the binary representation of %d to the power %d?" % (base, n), str(ans)


def gen_modpow(seed, cheap=False):
    r = random.Random(seed)
    a = r.randint(2, 30)
    k = r.randint(3, 6) if cheap else r.randint(12, 18)
    m = r.randrange(1000, 10000) if cheap else r.randrange(100000, 1000000)
    while not _is_prime(m):
        m += 1
    ans = pow(a, 10 ** k, m)
    return ("What is %d to the power 10^%d modulo %d? Give the remainder, from 0 to %d." % (a, k, m, m - 1)), str(ans)


def gen_lcg_parity(seed, cheap=False):
    r = random.Random(seed)
    a = r.choice([48271, 16807, 69621, 40692])
    m = 2147483647
    x0 = r.randint(1, 1000)
    n = r.randint(40, 200) if cheap else r.randint(1000, 5000)
    x, even = x0, 0
    for _ in range(n):
        x = (a * x) % m
        if x % 2 == 0:
            even += 1
    prompt = ("Let x0 = %d and x(k+1) = (%d * x(k)) mod %d for k = 0, 1, 2, and so on. "
              "How many of x1, x2, ..., x%d are even numbers?" % (x0, a, m, n))
    return prompt, str(even)


def gen_divisor_product(seed, cheap=False):
    r = random.Random(seed)
    lo, hi, need = (100, 2000, 12) if cheap else (2000, 20000, 24)
    while True:
        n = r.randint(lo, hi)
        if len(_divisors(n)) >= need:
            break
    ans = 1
    for d in _divisors(n):
        ans *= d
    return "What is the product of all positive divisors of %d?" % n, str(ans)


GENERATORS = {
    "bigint_mul_add": gen_bigint_mul_add,
    "digit_sum_pow": gen_digit_sum_pow,
    "bit_count_pow": gen_bit_count_pow,
    "modpow": gen_modpow,
    "lcg_parity": gen_lcg_parity,
    "divisor_product": gen_divisor_product,
}
LEVEL_CHOICES = ("hard", "cheap")


def make_item(family, seed, qid, split, level="hard"):
    if level not in LEVEL_CHOICES:
        raise ValueError("level is hard or cheap: %r" % (level,))
    prompt, answer = GENERATORS[family](seed, cheap=(level == "cheap"))
    return {"id": qid, "q": family, "family": family, "split": split, "seed": seed, "level": level,
            "prompt": prompt + SUFFIX, "answer": answer}


def make_train(k=6, level="hard"):
    return [make_item(TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)], 1000 + i, "tr%02d" % i, "train", level) for i in range(k)]


def make_val_block(block, k=6, level="hard"):
    return [make_item(TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)], 2000 + 100 * block + i,
                      "va%02d_%02d" % (block, i), "validation", level) for i in range(k)]


def make_probe(per_family=2, level="cheap", seed0=5000):
    """A probe set for the host alone (calibrate.py): per_family items of each TRAIN family at a level."""
    out = []
    for f_i, fam in enumerate(TRAIN_FAMILIES):
        for i in range(per_family):
            out.append(make_item(fam, seed0 + 10 * f_i + i, "pr_%s_%02d" % (fam, i), "probe", level))
    return out


def load_panel(path=PANEL):
    by = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                by[q["id"]] = q
    return by


def make_test(k_gen=8, panel_path=PANEL):
    panel = load_panel(panel_path)
    items = []
    for qid in PANEL_HARD5:
        q = panel[qid]
        items.append({"id": qid, "q": qid, "family": "panel_" + q["category"], "split": "test", "seed": None,
                      "prompt": q["prompt"], "answer": str(q["answer"])})
    for i in range(k_gen):
        items.append(make_item("divisor_product", 3000 + i, "te_dp%02d" % i, "test"))
    return items


def check_disjoint(train, val_blocks, test):
    """Raises ValueError when a prompt or an id appears in two splits, or a TRAIN/VAL item is a panel item."""
    panel_prompts = {q["prompt"] for q in load_panel().values()}
    seen_prompts, seen_ids = {}, {}
    groups = [("train", train), ("test", test)] + [("val%d" % i, b) for i, b in enumerate(val_blocks)]
    for name, items in groups:
        for it in items:
            if it["id"] in seen_ids:
                raise ValueError("id %s in %s and %s" % (it["id"], seen_ids[it["id"]], name))
            seen_ids[it["id"]] = name
            if it["prompt"] in seen_prompts and seen_prompts[it["prompt"]] != name:
                raise ValueError("prompt of %s is in %s and %s" % (it["id"], seen_prompts[it["prompt"]], name))
            seen_prompts[it["prompt"]] = name
            if name in ("train",) or name.startswith("val"):
                if it["prompt"] in panel_prompts:
                    raise ValueError("%s is a panel item (TRAIN and VALIDATION must be generated)" % it["id"])
    return True


def write_jsonl(items, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return path


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
