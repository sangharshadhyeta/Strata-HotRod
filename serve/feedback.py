"""serve/feedback.py - outcomes for finished completions: the labels a learner (and a person) can use without rerunning a question.

A client tells the server what happened to a completion it got: accepted, rejected (also a regenerate: it asked again), or edited (the text it
kept instead).  The server keeps the labelled prompt and answer as one JSON line in `<memory folder>/feedback.jsonl` (0600), and `pairs()` turns
the lines into preference pairs of the SAME prompt (chosen, rejected): the signal docs/DESIGN-living-model.md section 7.1 asks for, in which the
question's difficulty cancels out because both answers are to it.  An accepted answer with no rejected twin is a label, not a pair, and is never
a training target on its own (a model reinforcing the answers it already gives).

Nothing is stored for a completion nobody labels: the server only remembers the last `ring` finished completions in memory (not on disk) so that
a label can name one by its id; after a restart or when it has left the ring a label must carry the messages and the answer itself.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import threading
import time

try:
    from .memory import normalize_tags, _visible
    from .memory_hook import text_of
except ImportError:   # run as a script
    from memory import normalize_tags, _visible
    from memory_hook import text_of

LABELS = ("accepted", "rejected", "edited")
FILE = "feedback.jsonl"
MAX_TEXT = 20000


def render(messages) -> str:
    """The prompt as text: each message as 'role: text', in order."""
    return "\n".join(f"{m.get('role', '?')}: {text_of(m.get('content')).strip()}" for m in messages if isinstance(m, dict))


def prompt_hash(messages) -> str:
    return hashlib.sha1(render(messages).encode("utf-8", "replace")).hexdigest()[:20]


class FeedbackLog:
    def __init__(self, directory: str, ring: int = 500, max_file_bytes: int = 20_000_000):
        self.path = os.path.join(directory, FILE)
        self.ring_size = ring
        self.max_file_bytes = max_file_bytes
        self._ring: "collections.OrderedDict[str, dict]" = collections.OrderedDict()
        self._lock = threading.Lock()
        os.makedirs(directory, mode=0o700, exist_ok=True)
        if os.path.exists(self.path):
            os.chmod(self.path, 0o600)

    # -- the server's side: a finished completion is remembered for a while, in memory only ---------------------------------------
    def note(self, cid: str, messages: list, answer: str, tags=()) -> None:
        if not cid or not isinstance(cid, str):
            return
        with self._lock:
            self._ring[cid] = {"messages": [m for m in messages if isinstance(m, dict)], "answer": answer[:MAX_TEXT], "tags": tuple(tags), "t": time.time()}
            self._ring.move_to_end(cid)
            while len(self._ring) > self.ring_size:
                self._ring.popitem(last=False)

    # -- the client's side: what happened to it -----------------------------------------------------------------------------------
    def record(self, cid: str | None, label: str, text: str | None = None, messages: list | None = None, answer: str | None = None, tags=None) -> dict:
        """Store one label.  The completion is found by `cid` in the ring, or given as `messages` and `answer`.  LookupError: neither.  ValueError: a bad body."""
        if label not in LABELS:
            raise ValueError(f"label: one of {', '.join(LABELS)}")
        if label == "edited" and (not isinstance(text, str) or not text.strip()):
            raise ValueError("an edited label needs text: the answer the client kept")
        with self._lock:
            held = self._ring.get(cid) if cid else None
        if held is not None:
            msgs, ans, tg = held["messages"], held["answer"], held["tags"]
        elif isinstance(messages, list) and isinstance(answer, str):
            msgs, ans, tg = [m for m in messages if isinstance(m, dict)], answer[:MAX_TEXT], ()
        else:
            raise LookupError("no such completion (the server remembers the last %d; after that send the messages and the answer with the label)" % self.ring_size)
        if tags is not None:
            tg = normalize_tags(tags)
        rec = {"t": time.time(), "id": cid or "", "label": label, "hash": prompt_hash(msgs), "prompt": render(msgs)[:MAX_TEXT], "answer": ans,
               "tags": list(tg)}
        if label == "edited":
            rec["text"] = text.strip()[:MAX_TEXT]
        with self._lock:
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if os.path.getsize(self.path) > self.max_file_bytes:
                self._drop_oldest_half()
        return rec

    def _records(self) -> list[dict]:
        out = []
        try:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(r, dict) and r.get("label") in LABELS and isinstance(r.get("hash"), str):
                        out.append(r)
        except OSError:
            pass
        return out

    def _drop_oldest_half(self) -> None:
        recs = self._records()
        recs = recs[len(recs) // 2:]
        tmp = self.path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)

    def pairs(self, scope=None, limit: int = 200) -> list[dict]:
        """Preference pairs of the same prompt: [{"prompt", "chosen", "rejected", "source", "tags", "t"}], newest first.  An edited label gives (the edit,
        the answer); an accepted and a rejected answer to the same prompt (same messages) give (the accepted, the rejected).  Identical texts and
        empty ones are not pairs.  `scope` as for the notes: a pair is seen by the tags it carries, and by everyone when it has none."""
        recs = [r for r in self._records() if _visible(r.get("tags"), scope)]
        out, seen = [], set()

        def add(r, chosen, rejected, source):
            key = (r["hash"], chosen, rejected)
            if key in seen or not chosen.strip() or not rejected.strip() or chosen.strip() == rejected.strip():
                return
            seen.add(key)
            out.append({"prompt": r["prompt"], "chosen": chosen, "rejected": rejected, "source": source, "tags": r.get("tags", []), "t": r["t"]})

        by_hash: dict[str, dict[str, list]] = {}
        for r in recs:
            if r["label"] == "edited" and isinstance(r.get("text"), str):
                add(r, r["text"], r["answer"], "edited")
            by_hash.setdefault(r["hash"], {}).setdefault(r["label"], []).append(r)
        for group in by_hash.values():
            for a in group.get("accepted", []):
                for j in group.get("rejected", []):
                    add(j, a["answer"], j["answer"], "accepted-vs-rejected")
        out.sort(key=lambda p: p["t"], reverse=True)
        return out[:max(0, limit)]

    def stats(self) -> dict:
        recs = self._records()
        counts = {k: 0 for k in LABELS}
        for r in recs:
            counts[r["label"]] += 1
        return {"labels": len(recs), **counts, "pair_count": len(self.pairs(limit=10**9)), "remembered": len(self._ring)}
