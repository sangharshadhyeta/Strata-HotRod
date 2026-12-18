"""serve/apichat.py - the API conversations the web page shows as chats (docs/API_CHAT_VIEW.md).

A program that posts to /v1/chat/completions, /v1/messages or /v1/responses is recorded here, in memory, unless the request
came from the web page itself (it says so in the X-Strata-Page header; the page's own chats are kept by the browser).  The
record is a side effect: the handler feeds it the same items it sends to the client, and nothing here waits for a reader -
a follower that is slow or gone is simply not waited for.  The record keeps the last `size` requests (config
"api_chat_view_size", 50 by default); the switch is "api_chat_view" (on by default; false keeps nothing).

Nothing here looks at what a message says: the request's text is copied as sent, and a non-text part becomes a short
placeholder ("[image]", "[tool call: name]").
"""
from __future__ import annotations

import collections
import threading
import time
import uuid

DEFAULT_SIZE = 50
TEXT_CHARS = 262144          # per message, and per kind of reply text (reasoning, answer): longer is cut, and marked
CHAT_PATHS = ("/v1/chat/completions", "/v1/messages", "/v1/responses")
PAGE_HEADER = "X-Strata-Page"     # the web page sends "1" on its own chat requests; those are not recorded here
ACTIVE = ("waiting", "answering")


def _cut(text: str) -> tuple[str, bool]:
    return (text[:TEXT_CHARS], True) if len(text) > TEXT_CHARS else (text, False)


def _part_text(part) -> str:
    """One content part of a message as sent: its text, or a placeholder for what is not text."""
    if isinstance(part, str):
        return part
    if not isinstance(part, dict):
        return "[content]"
    kind = part.get("type")
    if kind in ("text", "input_text", "output_text") and isinstance(part.get("text"), str):
        return part["text"]
    if kind == "thinking" and isinstance(part.get("thinking"), str):
        return part["thinking"]
    if kind == "tool_result":
        return _content_text(part.get("content"))
    if kind == "tool_use":
        return f"[tool call: {part.get('name') or '?'}]"
    if kind in ("image", "image_url", "input_image"):
        return "[image]"
    if kind in ("document", "file", "input_file"):
        return "[file]"
    return f"[{kind}]" if isinstance(kind, str) else "[content]"


def _content_text(content) -> str:
    """A message's content as sent: a string, or its parts joined by new lines (each part as _part_text says)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_part_text(p) for p in content)
    return "[content]"


def request_messages(path: str, req: dict) -> list[dict]:
    """The request's messages as {"role", "text"} in the order sent (a system prompt first, where the dialect has one)."""
    out: list[dict] = []

    def add(role, text):
        text, cut = _cut(text)
        out.append({"role": role, "text": text, **({"truncated": True} if cut else {})})

    if path == "/v1/responses":
        if isinstance(req.get("instructions"), str):
            add("system", req["instructions"])
        inp = req.get("input")
        if isinstance(inp, str):
            add("user", inp)
        for item in inp if isinstance(inp, list) else []:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind == "function_call":
                add("assistant", f"[tool call: {item.get('name') or '?'}]")
            elif kind == "function_call_output":
                add("tool", _content_text(item.get("output")))
            else:
                add(item.get("role") or "user", _content_text(item.get("content")) if "content" in item else "")
        return out
    if path == "/v1/messages" and req.get("system") is not None:
        add("system", _content_text(req.get("system")))
    for m in req.get("messages") if isinstance(req.get("messages"), list) else []:
        if not isinstance(m, dict):
            continue
        text = _content_text(m.get("content"))
        for call in m.get("tool_calls") or []:           # OpenAI: the calls an assistant message made
            fn = call.get("function") if isinstance(call, dict) else None
            name = fn.get("name") if isinstance(fn, dict) else None
            text = f"{text}\n[tool call: {name or '?'}]" if text else f"[tool call: {name or '?'}]"
        add(str(m.get("role") or "user"), text)
    return out


def _speed_of(entry):
    """tokens per second from the first piece to the end, or None when there is no measured span (not invented)."""
    n = (entry.get("usage") or {}).get("output_tokens")
    if not n or entry.get("first_at") is None or entry.get("ended_at") is None:
        return None
    span = entry["ended_at"] - entry["first_at"]
    return round(n / span, 2) if span >= 0.25 else None


class ApiChats:
    """The bounded record.  Every method takes the one lock for memory work only (no I/O, no waiting for a reader)."""

    def __init__(self, enabled: bool = True, size: int = DEFAULT_SIZE):
        self.enabled = bool(enabled)
        self.size = int(size)
        self.entries: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self.cond = threading.Condition()
        self.warned = False

    # -- the writers (the request's handler and its engine stream) -------------------------------------------------
    def begin(self, path: str, req: dict):
        """A new entry for this request, or None (the switch is off, or the request is not a chat request)."""
        if not self.enabled or path not in CHAT_PATHS:
            return None
        try:
            entry = {"id": uuid.uuid4().hex[:12], "path": path, "model": req.get("model") if isinstance(req.get("model"), str) else None,
                     "stream": bool(req.get("stream")), "started_at": time.time(), "first_at": None, "ended_at": None,
                     "state": "waiting", "messages": request_messages(path, req), "parts": {"text": [], "reasoning": []},
                     "chars": {"text": 0, "reasoning": 0}, "truncated": {"text": False, "reasoning": False},
                     "usage": None, "finish": None, "timings": None, "error": None, "version": 0}
        except Exception as e:                    # a body the copy cannot read is not recorded; the request goes on
            if not self.warned:
                self.warned = True
                print(f"[strata] API chat view: a request was not recorded ({type(e).__name__}: {e})", flush=True)
            return None
        with self.cond:
            self.entries[entry["id"]] = entry
            while len(self.entries) > self.size:
                self.entries.popitem(last=False)
            self.cond.notify_all()
        return entry

    def absorb(self, entry, api: str, item) -> None:
        """One item the handler sends to the client (a chunk, a Responses event, an Anthropic event): its text, reasoning,
        usage and finish reason are copied; the item itself is not changed.  Never raises (the reply must not fail)."""
        try:
            text, reasoning, usage, timings, finish = _item_parts(api, item)
        except Exception:
            return
        if not (text or reasoning or usage or timings or finish):
            return
        with self.cond:
            if text or reasoning:
                if entry["first_at"] is None:
                    entry["first_at"] = time.time()
                entry["state"] = "answering"
            for kind, value in (("text", text), ("reasoning", reasoning)):
                if not value or entry["truncated"][kind]:
                    continue
                room = TEXT_CHARS - entry["chars"][kind]
                piece = value[:room]
                entry["parts"][kind].append(piece)
                entry["chars"][kind] += len(piece)
                if len(piece) < len(value):
                    entry["truncated"][kind] = True
            if usage:
                entry["usage"] = usage
            if timings:
                entry["timings"] = timings
            if finish:
                entry["finish"] = finish
            entry["version"] += 1
            self.cond.notify_all()

    def fail(self, entry, message: str) -> None:
        with self.cond:
            if entry["error"] is None:
                entry["error"], entry["state"] = str(message)[:2000], "error"
                entry["version"] += 1
                self.cond.notify_all()

    def end(self, entry, outcome: str = "completed") -> None:
        """The request is over: its state is final (the reply as far as it got, when it stopped early)."""
        with self.cond:
            if entry["ended_at"] is None:
                entry["ended_at"] = time.time()
            if entry["state"] in ACTIVE:
                entry["state"] = "disconnected" if outcome == "disconnected" else "done"
            entry["version"] += 1
            self.cond.notify_all()

    # -- the readers (the page, through GET /api/chats) ------------------------------------------------------------
    def _summary(self, e) -> dict:
        first = next((m["text"] for m in e["messages"] if m["role"] == "user"), "")
        return {"id": e["id"], "started_at": e["started_at"], "path": e["path"], "model": e["model"], "stream": e["stream"],
                "state": e["state"], "finish": e["finish"], "error": e["error"], "preview": first[:120]}

    def listing(self) -> dict:
        with self.cond:
            chats = [self._summary(e) for e in reversed(self.entries.values())]
        return {"enabled": self.enabled, "size": self.size, "chats": chats}

    def remove(self, entry_id: str) -> bool:
        """Take one finished entry out of the list (False: no such entry, or its request is still running)."""
        with self.cond:
            e = self.entries.get(entry_id)
            if e is None or e["state"] in ACTIVE:
                return False
            del self.entries[entry_id]
            self.cond.notify_all()                 # a page following it sees the entry gone and stops
            return True

    def clear(self) -> int:
        """Take every finished entry out of the list; the requests still running stay.  -> how many went."""
        with self.cond:
            gone = [k for k, e in self.entries.items() if e["state"] not in ACTIVE]
            for k in gone:
                del self.entries[k]
            self.cond.notify_all()
            return len(gone)

    def view(self, entry_id: str):
        """One entry in full (its reply as far as it has come), or None."""
        with self.cond:
            e = self.entries.get(entry_id)
            if e is None:
                return None
            return {**self._summary(e), "messages": list(e["messages"]), "text": "".join(e["parts"]["text"]),
                    "reasoning": "".join(e["parts"]["reasoning"]), "truncated": dict(e["truncated"]),
                    "usage": e["usage"], "timings": e["timings"], "ended_at": e["ended_at"], "first_at": e["first_at"],
                    "tok_s": _speed_of(e)}

    def follow(self, entry_id: str, sent: dict, wait_s: float = 1.0):
        """What a live entry has that `sent` does not (`sent`: {"text": pieces sent, "reasoning": pieces sent, "version": n},
        updated in place), once something changed or `wait_s` passed.  None when the entry is gone.  done=True once its
        end is in the answer (the follower stops there)."""
        with self.cond:
            e = self.entries.get(entry_id)
            if e is None:
                return None
            if not self._fresh(e, sent):
                self.cond.wait(wait_s)
                e = self.entries.get(entry_id)
                if e is None:
                    return None
            new = {k: "".join(e["parts"][k][sent[k]:]) for k in ("text", "reasoning")}
            for k in ("text", "reasoning"):
                sent[k] = len(e["parts"][k])
            sent["version"] = e["version"]
            return {"state": e["state"], "finish": e["finish"], "error": e["error"], "usage": e["usage"],
                    "timings": e["timings"], "tok_s": _speed_of(e), "text": new["text"],
                    "reasoning": new["reasoning"], "done": e["ended_at"] is not None}

    @staticmethod
    def _fresh(e, sent) -> bool:
        return (len(e["parts"]["text"]) > sent["text"] or len(e["parts"]["reasoning"]) > sent["reasoning"]
                or e["version"] != sent.get("version"))


def _usage(u):
    """The token counts in one shape: output_tokens / input_tokens (OpenAI's completion_tokens / prompt_tokens too)."""
    if not isinstance(u, dict):
        return None
    out = u.get("completion_tokens", u.get("output_tokens"))
    inp = u.get("prompt_tokens", u.get("input_tokens"))
    if out is None and inp is None:
        return None
    return {"output_tokens": out, "input_tokens": inp}


def _item_parts(api: str, item):
    """(text, reasoning, usage, timings, finish) of one item, by dialect; missing parts are empty."""
    if item is None:
        return "", "", None, None, None
    if api == "openai":
        choices = item.get("choices") or [{}]
        delta = choices[0].get("delta") or {}
        finish = choices[0].get("finish_reason")
        return (delta.get("content") or "", delta.get("reasoning_content") or "", _usage(item.get("usage")),
                item.get("timings") if isinstance(item.get("timings"), dict) else None,
                finish if isinstance(finish, str) else None)
    if api == "responses":
        kind = item.get("type")
        resp = item.get("response") or {}
        delta = item.get("delta") or ""
        finish = resp.get("status") if kind == "response.completed" else None
        return ("" if kind != "response.output_text.delta" else delta,
                "" if kind != "response.reasoning_text.delta" else delta,
                _usage(resp.get("usage")) if kind == "response.completed" else None, None,
                finish if isinstance(finish, str) else None)
    _, event = item
    delta = event.get("delta") or {}
    if event.get("type") == "message_delta":
        stop = delta.get("stop_reason")
        return "", "", _usage(event.get("usage")), None, stop if isinstance(stop, str) else None
    return (delta.get("text") or "", delta.get("thinking") or "", _usage(event.get("usage")), None, None)
