"""Step-mode hand-off: the live trigger on the host's stream, and the donor step's end (serve/step_mode.py).

A port of the calibrated relay in /root/.claude/jobs/743230e4/tmp/transfer/pipeline (not imported from there). Provenance:
  C = 500 chars per chunk, GAP = 0.004 s burst grouping ........ trigger.py (C, GAP)
  A  mean tokens per verify burst of the bursts starting in the chunk     trigger.signals
  N  nomic cosine to the best earlier chunk (>= 3 back)                   trigger.signals
  S  share of the chunk's 6-word shingles seen earlier                    trigger.signals
  th  pooled 75th percentile of A, N, S over the reference streams        handoff_test.thresholds(); values in step_trigger_th.json
  two3  at least two of the three signals above th                        user, 19 Dec ("two of the three signals")
  MIN_CHUNK = 8, pair rule: chunks i and i+1 both two3, fire at i+1      handoff_test.MIN_CHUNK, handoff_test.pair_trigger
  CAP = 700, WIN = 32, STEADY = 0.90, DROP = 0.12                         handoff_test.CAP/WIN/STEADY/DROP, relay_loop.py
  donor step end: window cosine of the donor's router trace, steady-then-drop  handoff_test.rule_table, ds_trace.read/curve,
                  relay_loop.ds_handback (minimum over layers; tail shortfall <= 16 tokens)
Live evaluation (class Trigger) follows relay_loop.Live: a chunk is evaluated once its text is complete and the bursts that start in it are
closed (an event at or after the chunk end with a gap >= GAP), so each value equals the offline value on the whole text.
"""
from __future__ import annotations

import json
import math
import os
import struct
import urllib.request

import numpy as np

C = 500
GAP = 0.004
MIN_CHUNK = 8
LINE_MAX = 6                      # the short loop's longest block, in lines (a fast loop is usually 2-3 lines)
LINE_COPIES = 4                   # copies in a row that make it a loop (no recorded reply had 3 and stopped there)
ONE_COPIES = 5                    # one line this often within ONE_WINDOW lines is a loop (on 358 recorded replies code lines reached 4)
ONE_WINDOW = 24
ONE_MIN_CHARS = 8
PAIR_COPIES = 3                   # two different lines this often each within PAIR_WINDOW lines (24 lines flagged quoted code, 16 did not)
PAIR_WINDOW = 16
LINE_MIN_CHARS = 100              # the copies' characters at least, so closing brackets or separators do not count
FAST_C = 250                      # the fast repeat path's own chunk: short loops are caught before a 500-char pair could
CAP = 700
WIN = 32
STEADY = 0.90
DROP = 0.12
K_ROUTE = 5                       # the router trace's expert ids per token row (ds_trace.read default)
TH_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step_trigger_th.json")
NOMIC_URL = "http://127.0.0.1:8791/v1/embeddings"
NOMIC_PREFIX = "clustering: "


def load_thresholds(path: str = TH_FILE) -> dict:
    """The stored th ({"A", "N", "S"}) and its provenance; raises ValueError when missing or malformed."""
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f"step trigger thresholds unreadable ({path}): {e}") from None
    th = doc.get("th") if isinstance(doc, dict) else None
    if not isinstance(th, dict) or any(not isinstance(th.get(k), (int, float)) or isinstance(th.get(k), bool) for k in "ANS"):
        raise ValueError(f"step trigger thresholds {path}: 'th' must hold numbers for A, N and S")
    out = {k: float(th[k]) for k in "ANS"}
    # S_REPEAT: the highest S any reference stream reached (the streams include their own long loops); a chunk above it repeats more of
    # its earlier text than anything the references did, which is the fast path's evidence (computed here, not set by hand)
    vals = [v for s in (doc.get("per_stream") or {}).values() for v in (s.get("S") or []) if isinstance(v, (int, float)) and v == v]
    if vals:
        out["S_REPEAT"] = float(max(vals))
    return out


def line_loop(lines: list, max_lines: int, copies: int) -> tuple | None:
    """The short loop: the text's last block of 1..max_lines lines written `copies` times in a row, exactly (indentation counts, blank
    lines do not). lines: [(char position, line)] of the complete non-blank lines. Returns (position where the repetition began, the
    block's line count), None when there is none or the copies are too short to tell (LINE_MIN_CHARS: closing brackets, separators)."""
    n = len(lines)
    for p in range(1, max_lines + 1):
        need = p * copies
        if n < need or any(lines[k][1] != lines[k + p][1] for k in range(n - need, n - p)):
            continue
        if sum(len(s) for _, s in lines[n - need:]) < LINE_MIN_CHARS:
            continue
        k = n - need
        while k > 0 and lines[k - 1][1] == lines[k - 1 + p][1]:
            k -= 1
        return lines[k][0], p
    return None


def filler_loop(lines: list, k: int, window: int) -> int | None:
    """The loop of one recurring line with other sentences between its copies, so no block repeats exactly: the last line is written for
    the k-th time within the last `window` non-blank lines. lines: as in line_loop. Returns the position of the first of those copies,
    None when there is none or the line is too short to tell (ONE_MIN_CHARS: braces, fences)."""
    if not lines or len(lines[-1][1].strip()) < ONE_MIN_CHARS:
        return None
    same = [pos for pos, s in lines[-window:] if s == lines[-1][1]]
    return same[-k] if len(same) >= k else None


def pair_loop(lines: list, k: int, window: int) -> int | None:
    """The varying-phrase loop: two or more different short lines each written k times within the last `window` non-blank lines (not
    necessarily back to back; other, non-repeating text may sit between them), the last line one of them. Returns the position of the
    earliest of those copies. Kept on regardless of the exact-copy rule (fast_level): it is its own signature, not a looser version of
    it (24 Dec, the user's rule)."""
    tail = [(pos, s) for pos, s in lines[-window:] if len(s.strip()) >= ONE_MIN_CHARS]
    often = {s for _, s in tail if sum(x == s for _, x in tail) >= k}
    if len(often) < 2 or not lines or lines[-1][1] not in often:
        return None
    return min(pos for pos, s in tail if s in often)


def exact_tail(text: str, max_unit: int, copies: int) -> int | None:
    """Copies back to back with nothing else between them, wherever the line ends fall (a sentence repeated inside one line has no
    repeated line): the text ends with a piece of ONE_MIN_CHARS..max_unit characters written `copies` times in a row, at least
    LINE_MIN_CHARS characters of it. Returns the position where the run began, None when there is none. A shorter smallest period
    (rules of dashes, "0, 0, 0") is not a loop."""
    n = len(text)
    for p in range(1, max_unit + 1):
        if p * copies > n:
            return None
        if text[n - 1] != text[n - 1 - p] or text[n - p * (copies - 1):] != text[n - p * copies:n - p]:
            continue
        if p < ONE_MIN_CHARS or not text[n - p:].strip():
            return None
        k = n - p * copies
        while k > 0 and text[k - 1] == text[k - 1 + p]:
            k -= 1
        if n - k < LINE_MIN_CHARS:
            return None
        for i in range(max(k, 1), min(k + p, n)):
            if text[i - 1] == "\n" or (text[i - 1] == " " and i >= 2 and text[i - 2] in ".?!"):
                return i
        return k
    return None


def chunk_ranges(n_chars: int, width: int = C) -> list:
    return [(a, min(n_chars, a + width)) for a in range(0, n_chars, width)]


def burst_list(events: list) -> list:
    """events: [(t, text)] in arrival order. Bursts: runs of events whose gaps are < GAP. Returns [(char_pos_of_first, n_events)]."""
    ts = [e[0] for e in events]
    pos = [0]
    for _, s in events:
        pos.append(pos[-1] + len(s))
    out = []
    i = 0
    while i < len(events):
        j = i + 1
        while j < len(events) and ts[j] - ts[j - 1] < GAP:
            j += 1
        out.append((pos[i], j - i))
        i = j
    return out


def signal_A(bursts: list, rng: list) -> list:
    out = []
    for a, b in rng:
        k = [n for p, n in bursts if a <= p < b]
        out.append(float(np.mean(k)) if k else float("nan"))
    return out


def signal_S(text: str, rng: list) -> list:
    seen = set()
    out = []
    for a, b in rng:
        w = text[a:b].split()
        sh = [" ".join(w[k:k + 6]) for k in range(max(0, len(w) - 5))]
        out.append(float(np.mean([s in seen for s in sh])) if sh else float("nan"))
        seen.update(sh)
    return out


def embed(texts: list, url: str = NOMIC_URL) -> np.ndarray:
    """Unit-normalised nomic embeddings ('clustering: ' prefix, batches of 8, as trigger.emb)."""
    out = []
    for i in range(0, len(texts), 8):
        body = json.dumps({"input": [NOMIC_PREFIX + t for t in texts[i:i + 8]], "model": "nomic"}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            j = json.load(resp)
        out += [d["embedding"] for d in j["data"]]
    m = np.array(out, np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def signal_N(vecs: np.ndarray) -> list:
    n = len(vecs)
    S = vecs @ vecs.T
    return [float(S[i, :i - 2].max()) if i >= 3 else float("nan") for i in range(n)]


def signals(events: list, emb=None, N: list | None = None) -> dict:
    """The three signals per chunk of a stream [(t, text)]: {"rng", "A", "N", "S", "text"}. N is the nomic signal: computed with
    emb (embed(texts) -> unit vectors) unless given."""
    text = "".join(s for _, s in events)
    rng = chunk_ranges(len(text))
    A = signal_A(burst_list(events), rng)
    S = signal_S(text, rng)
    if N is None:
        vecs = emb([text[a:b] for a, b in rng]) if rng else np.zeros((0, 1), np.float32)
        N = signal_N(vecs) if rng else []
    return {"rng": rng, "A": A, "N": list(N), "S": S, "text": text}


def q_linear(values: list, q: float) -> float:
    """numpy's default (linear) quantile."""
    v = sorted(values)
    idx = q * (len(v) - 1)
    lo = math.floor(idx)
    hi = min(lo + 1, len(v) - 1)
    return float(v[lo] + (v[hi] - v[lo]) * (idx - lo))


def thresholds(streams: list) -> tuple:
    """handoff_test.thresholds(): pooled 75th percentiles over the reference signals (chunks 3 on; S only where S > 0).
    streams: [signals(...) dicts]. Returns (th, counts)."""
    pool = {"A": [], "N": [], "S": []}
    for r in streams:
        for k in "ANS":
            pool[k] += [v for v in r[k][3:] if v == v]
    pool["S"] = [v for v in pool["S"] if v > 0]
    th = {k: q_linear(pool[k], 0.75) for k in "ANS"}
    counts = {k: len(pool[k]) for k in "ANS"}
    return th, counts


def chunk_rows(r: dict, th: dict) -> list:
    rows = []
    for i, (a, b) in enumerate(r["rng"]):
        row = {"i": i, "start": a, "end": b}
        hi = []
        for k in "ANS":
            v = float(r[k][i])
            row[k] = None if v != v else round(v, 4)
            hi.append(v == v and v > th[k])
        row["hi"] = hi
        row["two3"] = sum(hi) >= 2
        rows.append(row)
    return rows


def pair_trigger(rows: list) -> int | None:
    """First i >= MIN_CHUNK with chunks i and i+1 both two3. Returns i+1 (the chunk whose end is the trigger point)."""
    for i in range(MIN_CHUNK, len(rows) - 1):
        if rows[i]["two3"] and rows[i + 1]["two3"]:
            return i + 1
    return None


def fast_rows(text: str, width: int) -> list:
    """The complete `width`-character chunks of text with their S alone (no embedding, no timing): what the fast repeat path reads."""
    rng = chunk_ranges(len(text) // width * width, width)
    return [{"i": i, "start": a, "end": b, "S": None if v != v else round(v, 4), "two3": False}
            for i, ((a, b), v) in enumerate(zip(rng, signal_S(text, rng)))]


def repeat_trigger(rows: list, s_repeat, n: int = 2, width: int = C) -> int | None:
    """The fast path for verbatim repetition: the first n (default 2) COMPLETE chunks in a row (after the first) whose S, the share of a chunk's 6-word
    shingles seen earlier, is above S_REPEAT (the most any reference stream reached). Returns the second one's index + 1 (like pair_trigger,
    the chunk whose end is the trigger point). No MIN_CHUNK, no pair rule: a model repeating a sentence hands over within two chunks.
    One chunk over the level is not enough (22 Dec): structured text - bullet lists, file names, identifiers - repeats 6-word runs
    legitimately now and then (a hand-off fired on such an analysis), a loop repeats in every chunk after it starts."""
    if s_repeat is None:
        return None
    s_repeat = round(s_repeat, 4)                      # the rows carry S rounded to 4 decimals (chunk_rows)

    def over(i):
        v = rows[i].get("S")
        return v is not None and v > s_repeat and rows[i]["end"] - rows[i]["start"] >= width

    n = max(1, int(n))
    for i in range(1, len(rows) - n + 1):
        if all(over(i + k) for k in range(n)):
            return i + n
    return None


def _word_positions(text: str) -> list:
    """[(char position, word)] of the whitespace-separated words (no pattern matching: a scan)."""
    out, i, n = [], 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        j = i
        while j < n and not text[j].isspace():
            j += 1
        if j > i:
            out.append((i, text[i:j]))
        i = j
    return out


def first_repeat_before(text: str, start: int) -> int:
    """The repetition began a little before the flagged chunk's start (the chunk that held its first copy was not flagged yet): the char
    position of the first word, in the chunk before `start`, whose 6-word shingle occurs again later in that chunk and the flagged one.
    `start` itself when there is none."""
    lo = max(0, start - C)
    words = [(p, w) for p, w in _word_positions(text[lo:start + C])]
    shingles = [" ".join(w for _, w in words[k:k + 6]) for k in range(max(0, len(words) - 5))]
    for k, sh in enumerate(shingles):
        if lo + words[k][0] >= start:
            break
        if sh in shingles[k + 1:]:
            return lo + words[k][0]
    return start


def loop_start(rows: list, fired: int, s_repeat, text: str | None = None) -> int:
    """The character position where the repetition that fired the trigger began: the first of the run of flagged chunks that ends at
    chunk `fired` (the last flagged one is rows[fired - 1]; the pair rule flags two chunks, the fast path one). A chunk is flagged when
    two of the three signals are above their th, or its S is above S_REPEAT. The text before it is what the models are handed."""
    if not rows or not fired:
        return 0
    flagged = lambda r: bool(r.get("two3")) or (s_repeat is not None and r.get("S") is not None and r["S"] > round(s_repeat, 4))
    j = min(fired, len(rows)) - 1
    if rows[j].get("exact"):                            # copies back to back: cut where they begin, nothing before them
        return int(rows[j]["start"])
    while j - 1 >= 0 and flagged(rows[j - 1]):
        j -= 1
    start = int(rows[j]["start"])
    return first_repeat_before(text, start) if text else start


def trim_to_boundary(text: str, pos: int) -> str:
    """text[:pos], cut back to the last line or sentence end in it, so the text the models continue does not end mid-sentence."""
    head = text[:max(0, pos)]
    cut = max(head.rfind("\n"), head.rfind(". "), head.rfind("? "), head.rfind("! "))
    return head[:cut + 1] if cut >= 0 else head


def cut_open_call(text: str, start: str, end: str) -> str:
    """text without a tool call the host began writing in its text and did not close: cut back to before the last `start` that no `end` follows
    (then to the line or sentence end before it).  start/end are the host parser's own call markers (serve/frontend.CALL_START/CALL_END).
    The donor has no tool list, so it would finish such a call in the host's markup as plain text; a real call is the host's to make."""
    i = text.rfind(start)
    if i < 0 or text.find(end, i) >= 0:
        return text
    return trim_to_boundary(text, i)


class Trigger:
    """The trigger evaluated while the host streams. add(t, s) per SSE event; True when the pair rule fires."""

    def __init__(self, th: dict, emb=embed):
        self.th = th
        self.emb = emb
        self.cache = {}
        self.ev = []
        self.pos = 0
        self.ready = 0
        self.fired = None
        self.rows = []
        self.fast_ready = 0
        self.lines = []
        self.line = []
        self.line_at = 0
        self.text = ""
        # step.fast_level 1.0 = the fast method takes only copies back to back (24 Dec, the user's rule); below 1.0 = the share rules
        self.exact = (th.get("S_REPEAT") or 0) >= 1.0

    def _exact(self, s: str) -> bool:
        """The exact-copies check inside lines, at every event."""
        self.text += s
        if self.fired is not None or self.th.get("S_REPEAT") is None:
            return False
        copies = max(2, int(self.th.get("LINE_COPIES", LINE_COPIES)))
        at = exact_tail(self.text, int(self.th.get("S_REPEAT_CHARS", FAST_C)), copies)
        if at is None:
            return False
        self.rows = [{"i": 0, "start": at, "end": len(self.text), "S": 1.0, "two3": False, "exact": True}]
        self.fired = 1
        return True

    def _short_loop(self, s: str) -> bool:
        """The short-loop path, at every line the event completes. When it fires, rows is one row covering the repetition."""
        level, copies = self.th.get("S_REPEAT"), int(self.th.get("LINE_COPIES", LINE_COPIES))
        parts = s.split("\n")
        for i, part in enumerate(parts):
            self.line.append(part)
            if i == len(parts) - 1:
                return False
            whole = "".join(self.line).rstrip()
            if whole:
                self.lines.append((self.line_at, whole))
            self.line_at += len("".join(self.line)) + 1
            self.line = []
            hit = None if level is None or self.fired is not None or copies < 2 else \
                line_loop(self.lines, int(self.th.get("LINE_MAX", LINE_MAX)), copies)
            block = hit is not None
            # the varying-phrase loop (two or more different short lines cycling, not necessarily back to back) is caught
            # regardless of fast_level: it is not an exact-copy rule, it is its own signature (24 Dec, the user's rule)
            if hit is None and whole and level is not None and self.fired is None:
                at = pair_loop(self.lines, int(self.th.get("PAIR_COPIES", PAIR_COPIES)), int(self.th.get("PAIR_WINDOW", PAIR_WINDOW)))
                hit = None if at is None else (at, 2)
                if at is None and not self.exact:
                    at = filler_loop(self.lines, int(self.th.get("ONE_COPIES", ONE_COPIES)), int(self.th.get("ONE_WINDOW", ONE_WINDOW)))
                    hit = None if at is None else (at, 1)
            if hit:
                self.rows = [{"i": 0, "start": hit[0], "end": self.line_at, "S": 1.0, "two3": False, "lines": hit[1], "exact": block}]
                self.fired = 1
                return True
        return False

    def _fast(self) -> bool:
        """The fast repeat path, at every complete fast chunk. When it fires, rows are the fast chunks and fired counts them."""
        level = self.th.get("S_REPEAT")
        width = int(self.th.get("S_REPEAT_CHARS", FAST_C))
        if self.fired is not None or level is None or self.pos // width <= self.fast_ready:
            return False
        self.fast_ready = self.pos // width
        rows = fast_rows("".join(s for _, s in self.ev), width)
        j = repeat_trigger(rows, level, self.th.get("S_REPEAT_CHUNKS", 3), width)
        if j is None:
            return False
        self.rows, self.fired = rows[:j], j
        return True

    def _vectors(self, texts: list) -> np.ndarray:
        miss = [t for t in texts if t not in self.cache]
        if miss:
            for t, v in zip(miss, self.emb(miss)):
                self.cache[t] = v
        return np.array([self.cache[t] for t in texts], np.float32)

    def add(self, t: float, s: str) -> bool:
        gap = (t - self.ev[-1][0]) if self.ev else 1e9
        p = self.pos
        self.ev.append((t, s))
        self.pos += len(s)
        if self._short_loop(s) or (self._exact(s) if self.exact else self._fast()):
            return True
        if gap >= GAP:                                  # this event closes every burst that started before p
            n = self.ready
            while (n + 1) * C <= p:
                n += 1
            if n > self.ready:
                self.ready = n
                return self._evaluate(n)
        return False

    def final(self) -> bool:
        if self.fired is not None or self.pos == 0:
            return self.fired is not None
        if not self.exact and self._fast():
            return True
        n = -(-self.pos // C)
        self.ready = n
        return self._evaluate(n)

    def _evaluate(self, n: int) -> bool:
        r = signals(self.ev, emb=self._vectors)
        self.rows = chunk_rows(r, self.th)[:n]
        j = pair_trigger(self.rows)
        if j is not None:
            self.fired = j
            return True
        return False


# ---- the donor step's end: the router trace of the donor's own decode ----------------------------------------------------------

def read_trace_bytes(d: bytes, k: int = K_ROUTE) -> list:
    """The DS4_TRACE reader (ds_trace.read): requests [{"prefill_rows", "decode": {layer: int array [n_tok, k]}}]. A request ends
    at a prefill chunk that follows decode rows. Bytes past a truncated record are ignored (the engine may still be writing)."""
    p = 0
    reqs = []
    cur = None
    last_dec = False
    while p < len(d):
        b = d[p]
        if b & 0x80:                                       # a prefill chunk: u8 (layer|0x80), u16 T, T x k int16
            layer = b & 0x7f
            if p + 3 > len(d):
                break
            T = d[p + 1] | (d[p + 2] << 8)
            n = T * k * 2
            if p + 3 + n > len(d):
                break
            if cur is None or last_dec:
                cur = {"prefill_rows": 0, "decode": {}}
                reqs.append(cur)
            if layer == 0:
                cur["prefill_rows"] += T
            p += 3 + n
            last_dec = False
        else:                                              # a decode record: u8 layer, u8 T (bit 7: AHEAD guesses follow), T x k int16
            layer = b
            if p + 2 > len(d):
                break
            T = d[p + 1]
            ahead = T & 0x80
            T &= 0x7f
            n = T * k * 2
            if p + 2 + n > len(d):
                break
            ids = np.frombuffer(d[p + 2:p + 2 + n], dtype="<i2").reshape(T, k).copy()
            p += 2 + n
            if ahead:
                if p + 2 > len(d):
                    break
                na1, na2 = d[p], d[p + 1]
                p += 2 + T * (na1 + na2) * 2
            if cur is None:
                cur = {"prefill_rows": 0, "decode": {}}
                reqs.append(cur)
            cur["decode"].setdefault(layer, []).append(ids)
            last_dec = True
    for r in reqs:
        r["decode"] = {l: np.concatenate(v) for l, v in r["decode"].items()}
    return reqs


def route_curve(decode: dict, W: int) -> list:
    """ds_trace.curve: cosine between consecutive windows of W rows, averaged over layers. [cos_1, cos_2, ...]."""
    L = sorted(decode)
    n = min(len(decode[l]) for l in L)
    ne = int(max(decode[l].max() for l in L)) + 1
    H = []
    for w0 in range(0, n - W + 1, W):
        h = np.zeros((len(L), ne), np.float32)
        for li, l in enumerate(L):
            np.add.at(h[li], decode[l][w0:w0 + W].ravel(), 1)
        H.append(h)

    def cos(a, b):
        return float(np.mean([(a[i] @ b[i]) / (np.linalg.norm(a[i]) * np.linalg.norm(b[i]) + 1e-9) for i in range(len(L))]))
    return [cos(H[i], H[i - 1]) for i in range(1, len(H))]


def rule_table(curve: list, eligible: set) -> list:
    """handoff_test.rule_table. Window k: steady = median of cos_prev of windows k-1..k-3 (must be >= STEADY); flag when
    cos_prev[k] < steady - DROP. Only windows in eligible may flag. curve[0] is None."""
    out = []
    for k in range(1, len(curve)):
        prev = [curve[k - j] for j in (1, 2, 3)] if k >= 4 else []
        steady = sorted(prev)[1] if len(prev) == 3 and None not in prev else None
        limit = steady - DROP if steady is not None else None
        flag = steady is not None and steady >= STEADY and k in eligible and curve[k] < limit
        out.append({"window": k, "cos_prev": curve[k], "steady": steady, "limit": limit,
                    "eligible": k in eligible, "flag": bool(flag)})
    return out


def char_at_token(texts: list, t: int) -> int:
    return sum(len(x) for x in texts[:t])


def donor_step_end(texts: list, trace: bytes, cap: int = CAP, win: int = WIN) -> dict:
    """The donor's text ends at the step-closed cut (handoff_test/relay_loop.ds_handback). texts: the donor's SSE texts, one per
    decode token. trace: the DS4_TRACE bytes written by the donor during this request. Raises ValueError when the trace does not match."""
    reqs = [q for q in read_trace_bytes(trace) if q["decode"]]
    if len(reqs) != 1:
        raise ValueError("expected one request with decode rows in the donor trace, found %d" % len(reqs))
    dec = reqs[0]["decode"]
    lens = {l: len(v) for l, v in dec.items()}
    n = min(lens.values())
    n_trace = n
    if max(lens.values()) - n > 3 or abs(len(texts) - n) > 16:
        raise ValueError("decode rows do not match the stream: trace rows per layer %d..%d, SSE events %d"
                         % (n, max(lens.values()), len(texts)))
    n = min(n, len(texts))
    dec = {l: v[:n] for l, v in dec.items()}
    curve = [None] + route_curve(dec, win)
    eligible = set(k for k in range(1, len(curve)) if win * (k + 1) <= min(cap, n))
    table = rule_table(curve, eligible)
    fired = [x for x in table if x["flag"]]
    exact = abs(len(texts) - n_trace) <= 16
    if fired:
        w = fired[0]["window"]
        cut_tok = win * w
        why = "drop"
    else:
        cut_tok = min(cap, n)
        why = "cap" if len(texts) >= cap else "ended"
    cut_char = char_at_token(texts, cut_tok) if exact else int(round(cut_tok * sum(len(x) for x in texts) / max(n, 1)))
    return {"decode_tokens": n, "layers": len(dec), "fired": fired[0] if fired else None, "why": why,
            "cut_tok": cut_tok, "cut_char": cut_char, "sse_events": len(texts), "exact": exact}
