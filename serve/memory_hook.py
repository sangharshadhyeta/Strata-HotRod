"""memory_hook.py - ties the conversation memory (serve/memory.py) to a chat request.

* At the START of a conversation the most relevant earlier passages are retrieved once, and that exact block is put at the start of the
  conversation's FIRST user message (not into the system message: retrieved text is quoted data and gets no system authority; and the system prompt, which
  agent clients share between conversations, keeps its start).  The block is then kept for the conversation, so every later turn of it carries the
  same bytes: the start of the prompt does not change from turn to turn and the prompt cache keeps working (a block that changed each turn would
  make the whole conversation be read again every time).
* Passages of the current conversation, and passages already in the prompt, are never retrieved: nothing is read twice.
* A finished turn is logged as text after the answer ends: the user's last message always; the model's answer only with log_answers (off by
  default: an answer written with notes in front of it repeats them, and "I don't know" or a guess stored as a note later comes back as a fact).
Off unless the server is given "memory_path"; a request can turn it off with "strata_memory": false.
"""
from __future__ import annotations

import collections
import hashlib
import threading

try:
    from .memory import MemoryStore, format_context
except ImportError:   # run as a script
    from memory import MemoryStore, format_context

SEPARATOR = "\n\n[End of retrieved notes. The user's message follows.]\n\n"


def text_of(content) -> str:
    """The text of a message's content: a string, or the text parts of the template's list form."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


class MemoryHook:
    def __init__(self, store: MemoryStore, k: int = 3, max_chars: int = 1800, min_cover: float = 0.35,
                 max_convs: int = 256, query_chars: int = 1000, log_answers: bool = False):
        self.store = store
        self.k = k
        self.max_chars = max_chars
        self.min_cover = min_cover              # a note must contain this share of the question's distinct words
        self.log_answers = log_answers          # the model's own answers are NOT logged by default: they repeat old notes, refusals and guesses
        self.max_convs = max_convs
        self.query_chars = query_chars
        self._blocks: "collections.OrderedDict[str, tuple[str, int]]" = collections.OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def conv_key(messages) -> str | None:
        """A conversation's key: a hash of its first user message (the same on every turn, since clients resend the history)."""
        for m in messages:
            if m.get("role") == "user":
                text = text_of(m.get("content")).strip()
                if text:
                    return hashlib.sha1(text[:2000].encode("utf-8", "replace")).hexdigest()[:20]
                return None
        return None

    def augment(self, messages: list) -> tuple[list, dict | None]:
        """-> (the messages to use, {"key", "notes", "chars", "fresh"} or None when there is nothing to say).  The caller's list and its dicts
        are not changed."""
        key = self.conv_key(messages)
        if key is None:
            return messages, None
        with self._lock:
            held = self._blocks.get(key)
            if held is not None:
                self._blocks.move_to_end(key)
        fresh = held is None
        if fresh:
            query = ""
            for m in reversed(messages):
                if m.get("role") == "user":
                    query = text_of(m.get("content")).strip()[:self.query_chars]
                    break
            present = "\n".join(text_of(m.get("content")) for m in messages)
            passages = self.store.search(query, k=self.k, exclude_conv=key, max_chars=self.max_chars,
                                         min_cover=self.min_cover, present_in=present)
            held = (format_context(passages), len(passages))
            with self._lock:
                self._blocks[key] = held          # also an empty block: "no notes" is frozen too
                while len(self._blocks) > self.max_convs:
                    self._blocks.popitem(last=False)
        block, notes = held
        if not block:
            return messages, None
        out = list(messages)
        for i, m in enumerate(out):
            if m.get("role") == "user":
                m2 = dict(m)
                c = m.get("content")
                if isinstance(c, str):
                    m2["content"] = block + SEPARATOR + c
                elif isinstance(c, list):
                    m2["content"] = [{"type": "text", "text": block + SEPARATOR}] + list(c)
                else:
                    return messages, None
                out[i] = m2
                break
        return out, {"key": key, "notes": notes, "chars": len(block), "fresh": fresh}

    def record(self, messages: list, answer: str) -> bool:
        """Log the turn that just ended: the last user message and the answer, under the conversation's key."""
        key = self.conv_key(messages)
        if key is None:
            return False
        last = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last = text_of(m.get("content")).strip()
                break
        ok_user = self.store.add_turn(key, "user", last)
        with self._lock:
            held = self._blocks.get(key)
        # an answer written WITH notes in front of it mostly repeats them: logging it would copy an old fact into a newer note and keep it alive
        # after the user has corrected it.  Such a conversation logs what the user said only.
        ok_asst = False
        if self.log_answers and not (held is not None and held[1] > 0):
            ok_asst = self.store.add_turn(key, "assistant", answer)
        return ok_user or ok_asst
