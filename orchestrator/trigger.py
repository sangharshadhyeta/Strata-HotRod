"""The hand-off trigger on Qwen's streamed text (orchestrator/front.py).

Copied from serve/step_trigger.py of branch handoff/page-all (the calibrated relay), the parts the trigger needs; not imported.
  C = 500 chars per chunk, GAP = 0.004 s burst grouping
  A  mean tokens per verify burst of the bursts starting in the chunk
  N  nomic cosine to the best earlier chunk (>= 3 back), from the nomic embeddings server (NOMIC_URL)
  S  share of the chunk's 6-word shingles seen earlier
  th  pooled 75th percentiles of A, N, S: trigger_th.json (copied from serve/step_trigger_th.json)
  two of the three signals above th; MIN_CHUNK = 8; the pair rule: chunks i and i+1 both two-of-three, fire at i+1.
If the nomic server does not answer, the trigger cannot be evaluated: Trigger.add raises EmbedError and the front lets Qwen finish.
"""
from __future__ import annotations

import json
import os

import numpy as np

C = 500
GAP = 0.004
MIN_CHUNK = 8
NOMIC_URL = "http://127.0.0.1:8791/v1/embeddings"
NOMIC_PREFIX = "clustering: "
HERE = os.path.dirname(os.path.abspath(__file__))
TH_FILE = os.path.join(HERE, "trigger_th.json")


class EmbedError(RuntimeError):
    pass


def load_thresholds(path: str = TH_FILE) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f"trigger thresholds unreadable ({path}): {e}") from None
    th = doc.get("th") if isinstance(doc, dict) else None
    if not isinstance(th, dict) or any(not isinstance(th.get(k), (int, float)) or isinstance(th.get(k), bool) for k in "ANS"):
        raise ValueError(f"trigger thresholds {path}: 'th' must hold numbers for A, N and S")
    return {k: float(th[k]) for k in "ANS"}


def chunk_ranges(n_chars: int) -> list:
    return [(a, min(n_chars, a + C)) for a in range(0, n_chars, C)]


def burst_list(events: list) -> list:
    """events: [(t, text)] in arrival order. Returns [(char_pos_of_first, n_events)] per burst."""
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
    """Unit-normalised nomic embeddings ('clustering: ' prefix, batches of 8)."""
    import urllib.error
    import urllib.request
    out = []
    for i in range(0, len(texts), 8):
        body = json.dumps({"input": [NOMIC_PREFIX + t for t in texts[i:i + 8]], "model": "nomic"}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                j = json.load(resp)
        except (OSError, ValueError, urllib.error.URLError) as e:
            raise EmbedError(f"nomic embeddings unavailable at {url}: {e}") from None
        out += [d["embedding"] for d in j["data"]]
    m = np.array(out, np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def signal_N(vecs: np.ndarray) -> list:
    n = len(vecs)
    S = vecs @ vecs.T
    return [float(S[i, :i - 2].max()) if i >= 3 else float("nan") for i in range(n)]


def signals(events: list, emb) -> dict:
    text = "".join(s for _, s in events)
    rng = chunk_ranges(len(text))
    A = signal_A(burst_list(events), rng)
    S = signal_S(text, rng)
    vecs = emb([text[a:b] for a, b in rng]) if rng else np.zeros((0, 1), np.float32)
    N = signal_N(vecs) if rng else []
    return {"rng": rng, "A": A, "N": list(N), "S": S, "text": text}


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


def pair_trigger(rows: list):
    """First i >= MIN_CHUNK with chunks i and i+1 both two-of-three. Returns i+1, or None."""
    for i in range(MIN_CHUNK, len(rows) - 1):
        if rows[i]["two3"] and rows[i + 1]["two3"]:
            return i + 1
    return None


class Trigger:
    """Evaluated while Qwen streams. add(t, s) per text event; True when the pair rule fires."""

    def __init__(self, th: dict, emb=embed):
        self.th = th
        self.emb = emb
        self.cache = {}
        self.ev = []
        self.pos = 0
        self.ready = 0
        self.fired = None
        self.rows = []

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
        if gap >= GAP:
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
