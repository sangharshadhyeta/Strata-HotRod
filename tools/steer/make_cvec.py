#!/usr/bin/env python3
"""make_cvec.py - a loop-steering control vector from the capture ring (SPEC-capture section C) and collect.py's items.

Per answer, the ring's C record holds, at each captured layer l, the residual sum over the answer's decode rows and the
row count (serve/capture_read.py activation_summaries). The per-answer mean is sums / count. Then, per layer l:
    direction[l] = mean over LOOP answers of the answer means - mean over NORMAL answers of the answer means
Each answer counts once, whatever its length. The direction is written raw (llama.cpp's convention: the engine applies
the scale at load), as a control-vector GGUF the engine's load_control_vectors (src/program/generate.cpp) reads:
    general.architecture = "controlvector", controlvector.model_hint = "qwen4exp",
    tensors direction.<l> (f32, shape [n_embd]) for each captured layer l >= 1 (layer 0 has none).

Matching: collect.py sends one request at a time, so the ring records written inside the run's time window are the
answers, in order. All of these are fatal (no partial result):
  1. one engine process in the window (the session part of the record's req, "e<pid>-<start>-<seq>");
  2. the seq suffix is consecutive (a gap means a record was dropped, or another writer shares the ring);
  3. the record count in the window equals the count of successful items;
  4. record i's t lies in item i's [sent_t - margin, recv_t + margin];
  5. the record's produced count is within --token-slack of the item's completion_tokens (skipped without usage);
  6. the reply ids never decrease (skipped for records written before the field existed).

Held-out check: the answers are split in two halves per class (seeded). A direction fitted on one half is scored on the
other: the AUC of loop vs normal per layer, both folds, and the in-sample AUC for contrast. Confound AUCs for the answer
length (produced tokens) and the prompt size show whether the split is only a length or context difference.

Capture point (unverified against a running engine): the C record at layer l sums mixed_, the router input of layer l
(verify.cpp, the capture call). The engine adds direction[l] after layer l's FFN write (include/strata/kernels/cvec.hpp),
so the two points differ by layer l's MoE output. The direction is written under the captured layer's number as is.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import struct
import sys
import tempfile
from array import array

DEFAULT_FORMAT_DIR = "/home/Projects/hotrod/Strata-living-model/serve"
WEAK_AUC = 0.7
MIN_PER_CLASS = 2
LOW_PER_CLASS = 8


class MatchError(Exception):
    pass


# ---- capture ring and items ----

def load_capture_read(format_dir):
    if not os.path.isfile(os.path.join(format_dir, "capture_read.py")):
        raise SystemExit("no capture_read.py in %s (--format-dir)" % format_dir)
    if format_dir not in sys.path:
        sys.path.insert(0, format_dir)
    import capture_read
    return capture_read


def load_items(path):
    """The successful items (status 200), the last success per id, in send order; and the count of error lines."""
    last = {}
    errors = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("status") != 200:
                errors += 1
                continue
            last[rec["id"]] = rec
    items = sorted(last.values(), key=lambda r: r["sent_t"])
    return items, errors


def load_labels(path, items):
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        labels = json.load(f)
    if not isinstance(labels, dict):
        raise SystemExit("labels file must be a JSON object of item id -> loop|normal|skip")
    known = {it["id"] for it in items}
    for key, value in labels.items():
        if key not in known:
            raise SystemExit("labels file names %s, which is not a successful item" % key)
        if value not in ("loop", "normal", "skip"):
            raise SystemExit("labels file: %s = %r (want loop, normal or skip)" % (key, value))
    return labels


def split_req(req):
    head, sep, tail = req.rpartition("-")
    if not sep or not tail.isdigit():
        raise MatchError("C record req %r has no sequence suffix" % req)
    return head, int(tail)


def match(items, crecs, margin, token_slack):
    """(item, record) pairs in order, or MatchError. The checks are listed in the module docstring."""
    if not items:
        raise MatchError("no successful items")
    t_lo = min(it["sent_t"] for it in items) - margin
    t_hi = max(it["recv_t"] for it in items) + margin
    window = [c for c in crecs if t_lo <= c["t"] <= t_hi]
    sessions = {split_req(c["req"])[0] for c in window}
    if len(sessions) > 1:
        raise MatchError("the window holds records of %d engine processes (%s): the run crossed an engine restart, "
                         "or another engine writes to this ring" % (len(sessions), sorted(sessions)))
    window.sort(key=lambda c: split_req(c["req"])[1])
    seqs = [split_req(c["req"])[1] for c in window]
    for a, b in zip(seqs, seqs[1:]):
        if b != a + 1:
            raise MatchError("seq gap %d -> %d inside the window: a record was dropped, or it was written outside the "
                             "window, or another writer shares the ring" % (a, b))
    if len(window) != len(items):
        raise MatchError("%d C records in the run's window, %d successful items: the counts must match (a request "
                         "without a record, an extra engine request, or a dropped record)" % (len(window), len(items)))
    pairs = []
    for i, (it, c) in enumerate(zip(items, window)):
        if not (it["sent_t"] - margin <= c["t"] <= it["recv_t"] + margin):
            raise MatchError("item %d (%s): its record's t %.3f is outside [%.3f, %.3f]"
                             % (i, it["id"], c["t"], it["sent_t"] - margin, it["recv_t"] + margin))
        usage = it.get("completion_tokens")
        if usage is not None and abs(c["produced"] - usage) > token_slack:
            raise MatchError("item %d (%s): record produced %d tokens, the server reported %d (slack %d)"
                             % (i, it["id"], c["produced"], usage, token_slack))
        pairs.append((it, c))
    replies = [c["reply"] for _, c in pairs if c.get("reply") is not None]
    for a, b in zip(replies, replies[1:]):
        if b < a:
            raise MatchError("reply ids decrease (%d then %d): the records are out of order" % (a, b))
    return pairs


def answer_means(crec):
    """{layer: array('d') of the answer's mean residual}, and the row count per layer (equal across layers)."""
    hidden = crec["hidden"]
    means, counts = {}, set()
    for layer in crec["layers"]:
        n = int(crec["counts"][layer])
        if n <= 0:
            raise MatchError("record %s has no rows at layer %d" % (crec["req"], layer))
        counts.add(n)
        s = crec["sums"][layer]
        if len(s) != hidden:
            raise MatchError("record %s: layer %d has %d sums, hidden is %d" % (crec["req"], layer, len(s), hidden))
        means[layer] = array("d", (x / n for x in s))
    if len(counts) != 1:
        raise MatchError("record %s: the layers count different row numbers %s" % (crec["req"], sorted(counts)))
    return means, counts.pop()


# ---- statistics ----

def mean_of(vectors):
    n = len(vectors)
    out = [0.0] * len(vectors[0])
    for v in vectors:
        for j, x in enumerate(v):
            out[j] += x
    return [x / n for x in out]


def direction(loop, normal, layer):
    lm = mean_of([a["means"][layer] for a in loop])
    nm = mean_of([a["means"][layer] for a in normal])
    return [x - y for x, y in zip(lm, nm)]


def dot(v, d):
    return sum(a * b for a, b in zip(v, d))


def norm(v):
    return math.sqrt(sum(a * a for a in v))


def auc(pos, neg):
    """P(score of a random pos > score of a random neg), ties counted half. None when a class is empty."""
    if not pos or not neg:
        return None
    vals = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    n = len(vals)
    rank_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[j + 1][0] == vals[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        rank_sum += avg * sum(1 for k in range(i, j + 1) if vals[k][1] == 1)
        i = j + 1
    u = rank_sum - len(pos) * (len(pos) + 1) / 2.0
    return u / (len(pos) * len(neg))


def halves(loop, normal, seed):
    """Two stratified halves: ((loop_a, normal_a), (loop_b, normal_b)) of answer indices, seeded."""
    rng = random.Random(seed)
    a_loop, b_loop, a_norm, b_norm = [], [], [], []
    for group, a, b in ((loop, a_loop, b_loop), (normal, a_norm, b_norm)):
        g = list(group)
        rng.shuffle(g)
        cut = (len(g) + 1) // 2
        a.extend(g[:cut])
        b.extend(g[cut:])
    return (a_loop, a_norm), (b_loop, b_norm)


def fmt_auc(x):
    return "  n/a" if x is None else "%5.3f" % x


# ---- control-vector GGUF (written and read here: stdlib only) ----

GGUF_ALIGN = 32
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kv, tensors):
    """kv: [(key, "str" | "u32", value)]; tensors: [(name, [floats])], each written as a 1-D f32 tensor."""
    head = bytearray(b"GGUF")
    head += struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, typ, value in kv:
        head += _gstr(key)
        if typ == "str":
            head += struct.pack("<I", 8) + _gstr(value)
        elif typ == "u32":
            head += struct.pack("<II", 4, value)
        else:
            raise ValueError("unknown kv type %s" % typ)
    data = bytearray()
    offsets = []
    for _, vals in tensors:
        data += b"\0" * ((-len(data)) % GGUF_ALIGN)
        offsets.append(len(data))
        data += struct.pack("<%df" % len(vals), *vals)
    for (name, vals), off in zip(tensors, offsets):
        head += _gstr(name) + struct.pack("<IQIQ", 1, len(vals), 0, off)
    blob = bytes(head) + b"\0" * ((-len(head)) % GGUF_ALIGN)
    with open(path, "wb") as f:
        f.write(blob)
        f.write(bytes(data))


def read_gguf(path):
    """(kv, tensors): kv {key: value}; tensors {name: (dims, ggml_type, [floats] for type 0)}."""
    with open(path, "rb") as f:
        buf = f.read()
    pos = [0]

    def take(fmt):
        v = struct.unpack_from(fmt, buf, pos[0])[0]
        pos[0] += struct.calcsize(fmt)
        return v

    def string():
        n = take("<Q")
        s = buf[pos[0]:pos[0] + n].decode("utf-8")
        pos[0] += n
        return s

    def value(t):
        if t in _SCALAR:
            return take(_SCALAR[t])
        if t == 8:
            return string()
        if t == 9:
            elem = take("<I")
            count = take("<Q")
            return [value(elem) for _ in range(count)]
        raise ValueError("unknown gguf value type %d" % t)

    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    pos[0] = 4
    version = take("<I")
    if version != 3:
        raise ValueError("GGUF v%d (this reader handles v3)" % version)
    n_tensors, n_kv = take("<Q"), take("<Q")
    kv = {}
    for _ in range(n_kv):
        key = string()
        kv[key] = value(take("<I"))
    infos = []
    for _ in range(n_tensors):
        name = string()
        dims = [take("<Q") for _ in range(take("<I"))]
        infos.append((name, dims, take("<I"), take("<Q")))
    align = kv.get("general.alignment", GGUF_ALIGN)
    data_start = pos[0] + (-pos[0]) % align
    tensors = {}
    for name, dims, ttype, off in infos:
        count = 1
        for d in dims:
            count *= d
        vals = list(struct.unpack_from("<%df" % count, buf, data_start + off)) if ttype == 0 else None
        tensors[name] = (dims, ttype, vals)
    return kv, tensors


# ---- the run ----

def analyse(answers, layers, seed, out_stream):
    loop = [a for a in answers if a["label"] == "loop"]
    normal = [a for a in answers if a["label"] == "normal"]
    lo_idx = [i for i, a in enumerate(answers) if a["label"] == "loop"]
    no_idx = [i for i, a in enumerate(answers) if a["label"] == "normal"]
    (la, na), (lb, nb) = halves(lo_idx, no_idx, seed)
    out_stream.write("%-6s %5s %6s %8s %8s %7s %7s %7s %7s %7s  %s\n"
                     % ("layer", "n_loop", "n_norm", "|dir|", "|act|", "|dir|/|act|", "a>b", "b>a", "held", "in-smp", "note"))
    out_stream.write("(a>b: fitted on half a, AUC on half b; b>a the reverse; held: their mean; in-smp: fitted and scored on "
                     "all answers, optimistic)\n")
    directions = {}
    held_aucs = {}
    for layer in layers:
        d_all = direction(loop, normal, layer)
        act = sum(norm(a["means"][layer]) for a in answers) / len(answers)
        in_smp = auc([dot(a["means"][layer], d_all) for a in loop], [dot(a["means"][layer], d_all) for a in normal])
        fold_aucs = []
        for fit_l, fit_n, test_l, test_n in ((la, na, lb, nb), (lb, nb, la, na)):
            d = direction([answers[i] for i in fit_l], [answers[i] for i in fit_n], layer)
            fold_aucs.append(auc([dot(answers[i]["means"][layer], d) for i in test_l],
                                 [dot(answers[i]["means"][layer], d) for i in test_n]))
        known = [x for x in fold_aucs if x is not None]
        held = sum(known) / len(known) if known else None
        note = ""
        if layer == 0:
            note = "layer 0: no direction in the GGUF"
        elif held is None:
            note = "held-out AUC undefined"
        elif held < WEAK_AUC:
            note = "WEAK (held-out < %.2f)" % WEAK_AUC
        out_stream.write("%-6d %5d %6d %8.3f %8.3f %7.4f %7s %7s %7s %7s  %s\n"
                         % (layer, len(loop), len(normal), norm(d_all), act, norm(d_all) / act if act else 0.0,
                            fmt_auc(fold_aucs[0]), fmt_auc(fold_aucs[1]), fmt_auc(held), fmt_auc(in_smp), note))
        directions[layer] = d_all
        held_aucs[layer] = held
    return directions, held_aucs


def confound(answers, out_stream):
    loop = [a for a in answers if a["label"] == "loop"]
    normal = [a for a in answers if a["label"] == "normal"]
    for key in ("produced", "prompt_chars"):
        a = auc([x[key] for x in loop], [x[key] for x in normal])
        out_stream.write("length check: AUC of %-12s loop vs normal = %s  (0.5 = no difference; far from 0.5 = the classes "
                         "differ in this)\n" % (key, fmt_auc(a)))


def run(args, out_stream=sys.stdout):
    capture_read = load_capture_read(args.format_dir)
    items, n_err = load_items(args.items)
    labels = load_labels(args.labels, items)
    crecs = capture_read.activation_summaries(args.ring, fingerprint=args.fingerprint or None, skip_bad=False)
    pairs = match(items, crecs, args.margin, args.token_slack)
    out_stream.write("matched %d answers (%d items, %d error lines ignored; %d ring C records in all)\n"
                     % (len(pairs), len(items), n_err, len(crecs)))
    layer_set = None
    hidden = None
    answers = []
    for it, c in pairs:
        label = labels.get(it["id"], it["label"])
        if label == "skip":
            continue
        means, n_rows = answer_means(c)
        if layer_set is None:
            layer_set, hidden = list(c["layers"]), c["hidden"]
        if list(c["layers"]) != layer_set or c["hidden"] != hidden:
            raise MatchError("record %s has other layers or hidden size than the first record" % c["req"])
        answers.append({"id": it["id"], "label": label, "produced": c["produced"], "rows": n_rows,
                        "prompt_chars": it.get("prompt_chars", 0), "means": means, "reply": c.get("reply")})
    n_loop = sum(a["label"] == "loop" for a in answers)
    n_normal = sum(a["label"] == "normal" for a in answers)
    out_stream.write("classes: %d loop, %d normal (labels overridden: %d; skipped: %d)\n"
                     % (n_loop, n_normal, len(labels), sum(1 for it, _ in pairs if labels.get(it["id"], it["label"]) == "skip")))
    if min(n_loop, n_normal) < MIN_PER_CLASS:
        raise MatchError("need at least %d answers per class" % MIN_PER_CLASS)
    if min(n_loop, n_normal) < LOW_PER_CLASS:
        out_stream.write("WARNING: fewer than %d answers in a class; the held-out numbers are noisy\n" % LOW_PER_CLASS)
    out_stream.write("captured layers %s, hidden %d, direction for layers >= 1\n" % (layer_set, hidden))
    loop_ids = [a["id"] for a in answers if a["label"] == "loop"]
    normal_ids = [a["id"] for a in answers if a["label"] == "normal"]
    out_stream.write("loop ids:   %s\nnormal ids: %s\n" % (" ".join(loop_ids), " ".join(normal_ids)))
    confound(answers, out_stream)
    directions, held = analyse(answers, layer_set, args.seed, out_stream)
    written = [l for l in layer_set if l >= 1]
    known = [held[l] for l in written if held[l] is not None]
    weak = [l for l in written if held[l] is not None and held[l] < WEAK_AUC]
    out_stream.write("held-out AUC over layers >= 1: mean %s; layers below %.2f: %s\n"
                     % (fmt_auc(sum(known) / len(known) if known else None), WEAK_AUC, weak or "none"))
    if args.out:
        if os.path.exists(args.out) and not args.force:
            raise SystemExit("%s exists; use --force to replace it" % args.out)
        kv = [("general.architecture", "str", "controlvector"), ("controlvector.model_hint", "str", "qwen4exp"),
              ("steer.n_loop", "u32", n_loop), ("steer.n_normal", "u32", n_normal)]
        tensors = [("direction.%d" % l, directions[l]) for l in written]
        write_gguf(args.out, kv, tensors)
        out_stream.write("wrote %s: %d direction tensors of %d floats (raw, scale 1.0 at load)\n"
                         % (args.out, len(tensors), hidden))
    return 0


# ---- self-test: a synthetic ring written with serve/capture_format.py ----

def _synthetic(tmp, format_dir, seed=7, n_answers=12, hidden=16, layers=(0, 4, 8)):
    """A ring (one segment) and items whose loop answers carry a known shift at layers 4 and 8."""
    fmt = load_capture_read(format_dir)
    import capture_format as cf
    rng = random.Random(seed)
    base = 1700000000.0
    mu = {l: [rng.gauss(0, 1) for _ in range(hidden)] for l in layers}
    shift = {}
    for l in (4, 8):
        u = [rng.gauss(0, 1) for _ in range(hidden)]
        s = norm(u)
        shift[l] = [3.0 * x / s for x in u]
    ring = os.path.join(tmp, "ring")
    os.makedirs(ring)
    seg = os.path.join(ring, "eng-4242-0.cap")
    items_path = os.path.join(tmp, "items.jsonl")
    items = []
    with open(seg, "wb") as f:
        f.write(cf.encode_header("fp-test", "synthetic", 0, base))
        for i in range(n_answers):
            label = "loop" if i % 2 == 0 else "normal"
            rows = rng.randint(5, 9)
            sums = {l: [0.0] * hidden for l in layers}
            for _ in range(rows):
                for l in layers:
                    for j in range(hidden):
                        x = mu[l][j] + (shift[l][j] if label == "loop" and l in shift else 0.0) + rng.gauss(0, 0.5)
                        sums[l][j] += x
            produced = rows + rng.randint(10, 60)
            t = base + 10.0 * i
            meta = {"req": "e4242-1700000000-%d" % i, "t": t - 0.2, "n": rows, "produced": produced, "reply": i + 1,
                    "every": 4, "hidden": hidden, "layers": list(layers)}
            flat = array("f", [x for l in layers for x in sums[l]])
            counts = array("i", [rows] * len(layers))
            f.write(cf.encode_record("C", meta, {"sums": ("f4", flat), "counts": ("i4", counts)}))
            items.append({"id": "%s-%d" % (label, i), "label": label, "status": 200, "sent_t": t - 9.0,
                          "recv_t": t - 0.5, "completion_tokens": produced, "prompt_chars": 100 + i,
                          "error": None})
    with open(items_path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
        f.write(json.dumps({"id": "loop-99", "label": "loop", "status": 500, "sent_t": base + 900,
                            "recv_t": base + 901, "error": "HTTP 500"}) + "\n")
    return fmt, ring, items_path, items, shift, layers


def selftest(format_dir):
    failures = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what)
        if not ok:
            failures.append(what)

    class _Capture:
        def __init__(self):
            self.text = []

        def write(self, s):
            self.text.append(s)
            sys.stdout.write(s)

    tmp = tempfile.mkdtemp(prefix="make_cvec_selftest_")
    fmt, ring, items_path, items, shift, layers = _synthetic(tmp, format_dir)
    crecs = fmt.activation_summaries(ring, fingerprint="fp-test", skip_bad=False)
    loaded, n_err = load_items(items_path)
    check(len(crecs) == 12 and len(loaded) == 12 and n_err == 1,
          "ring holds 12 C records, items 12 successes and 1 error line (ignored)")
    pairs = match(loaded, crecs, margin=2.0, token_slack=1)
    check(len(pairs) == 12, "match pairs all 12 answers in order")

    answers = []
    for it, c in pairs:
        means, n_rows = answer_means(c)
        answers.append({"id": it["id"], "label": it["label"], "produced": c["produced"], "rows": n_rows,
                        "prompt_chars": it["prompt_chars"], "means": means, "reply": c["reply"]})
    d = {l: direction([a for a in answers if a["label"] == "loop"], [a for a in answers if a["label"] == "normal"], l)
         for l in (4, 8)}
    # independent recompute from the raw sums of the loop answers and the normal answers
    for l in (4, 8):
        sums_l = {"loop": [0.0] * 16, "normal": [0.0] * 16}
        cnt = {"loop": 0, "normal": 0}
        for it, c in pairs:
            n = c["counts"][l]
            cnt[it["label"]] += 1
            for j, x in enumerate(c["sums"][l]):
                sums_l[it["label"]][j] += x / n
        ref = [sums_l["loop"][j] / cnt["loop"] - sums_l["normal"][j] / cnt["normal"] for j in range(16)]
        check(max(abs(a - b) for a, b in zip(ref, d[l])) < 1e-9, "direction at layer %d equals the recomputed loop-normal mean" % l)
        cos = dot(d[l], shift[l]) / (norm(d[l]) * norm(shift[l]))
        check(cos > 0.9, "direction at layer %d recovers the planted shift (cos %.3f)" % (l, cos))

    _, held = analyse(answers, list(layers), seed=0, out_stream=_Capture())
    check(held[4] is not None and held[4] >= 0.9 and held[8] is not None and held[8] >= 0.9,
          "held-out AUC at layers 4 and 8 >= 0.9 on the planted shift (got %s, %s)" % (held[4], held[8]))

    # the whole run through the public path: labels, GGUF and round trip
    out = os.path.join(tmp, "cvec.gguf")
    labels_path = os.path.join(tmp, "labels.json")
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump({"loop-0": "normal"}, f)
    ns = argparse.Namespace(format_dir=format_dir, items=items_path, labels=None, ring=ring, fingerprint="fp-test",
                            margin=2.0, token_slack=1, seed=0, out=out, force=False)
    cap2 = _Capture()
    check(run(ns, cap2) == 0 and os.path.exists(out), "run writes the GGUF")
    kv, tens = read_gguf(out)
    check(kv.get("general.architecture") == "controlvector" and kv.get("controlvector.model_hint") == "qwen4exp",
          "GGUF: general.architecture controlvector, model_hint qwen4exp")
    check(sorted(tens) == ["direction.4", "direction.8"], "GGUF: direction.4 and direction.8 only (no layer 0)")
    check(all(tens[k][0] == [16] and tens[k][1] == 0 for k in tens), "GGUF: each tensor is f32 of shape [hidden]")
    d4 = direction([a for a in answers if a["label"] == "loop"], [a for a in answers if a["label"] == "normal"], 4)
    f4 = list(struct.unpack("<16f", struct.pack("<16f", *d4)))
    check(tens["direction.4"][2] == f4, "GGUF round trip: direction.4 values equal the f32 of the direction")
    check(kv.get("steer.n_loop") == 6 and kv.get("steer.n_normal") == 6, "GGUF records the class sizes")

    ns.labels = labels_path
    ns.out = os.path.join(tmp, "relabelled.gguf")
    check(run(ns, _Capture()) == 0, "run with a label override completes")
    kv2, tens2 = read_gguf(ns.out)
    check(kv2.get("steer.n_loop") == 5 and kv2.get("steer.n_normal") == 7, "label override moves loop-0 to normal")
    check(tens2["direction.4"][2] != tens["direction.4"][2], "label override changes the direction")

    # negative cases: each must refuse loudly
    def refuses(what, recs, its, token_slack=1):
        try:
            match(its, recs, margin=2.0, token_slack=token_slack)
        except MatchError as e:
            check(True, "refuses: %s (%s)" % (what, str(e)[:110]))
            return
        check(False, "refuses: %s (it passed)" % what)

    dropped = copy.deepcopy(crecs)
    del dropped[5]
    refuses("a dropped middle record", dropped, loaded)
    shifted = copy.deepcopy(crecs)
    shifted[3]["t"] += 500.0
    refuses("a record written outside the run's window", shifted, loaded)
    tok = copy.deepcopy(loaded)
    tok[2]["completion_tokens"] += 50
    refuses("a token count off by 50", crecs, tok)
    other = copy.deepcopy(crecs)
    other[1]["req"] = "e9999-1700000000-1"
    refuses("records of two engine processes", other, loaded)
    swapped = copy.deepcopy(crecs)
    swapped[0]["t"], swapped[7]["t"] = swapped[7]["t"], swapped[0]["t"]
    refuses("record times swapped between answers", swapped, loaded)
    reordered = copy.deepcopy(crecs)
    reordered[4]["reply"], reordered[5]["reply"] = 9, 2
    refuses("reply ids out of order", reordered, loaded)

    shutil.rmtree(tmp, ignore_errors=True)
    if failures:
        print("make_cvec selftest: %d FAILED" % len(failures))
        return 1
    print("make_cvec selftest: all passed")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ring", help="the capture ring directory (segment files eng-*.cap / seg-*.cap)")
    p.add_argument("--items", help="collect.py's JSONL")
    p.add_argument("--labels", help="optional JSON object: item id -> loop | normal | skip")
    p.add_argument("--out", help="the control-vector GGUF to write")
    p.add_argument("--format-dir", default=DEFAULT_FORMAT_DIR, help="the dir with capture_read.py and capture_format.py")
    p.add_argument("--fingerprint", default="", help="only segments with this engine fingerprint (default: any)")
    p.add_argument("--margin", type=float, default=2.0, help="seconds of slack on the time window (default 2)")
    p.add_argument("--token-slack", type=int, default=1, help="allowed |produced - completion_tokens| (default 1)")
    p.add_argument("--seed", type=int, default=0, help="the held-out split's seed (default 0)")
    p.add_argument("--force", action="store_true", help="replace an existing --out")
    p.add_argument("--selftest", action="store_true", help="run the self-test on a synthetic ring")
    args = p.parse_args(argv)
    if args.selftest:
        return selftest(args.format_dir)
    missing = [n for n in ("ring", "items", "out") if getattr(args, n) is None]
    if missing:
        p.error("required: " + " ".join("--" + m for m in missing))
    try:
        return run(args)
    except MatchError as e:
        print("MATCH FAILED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
