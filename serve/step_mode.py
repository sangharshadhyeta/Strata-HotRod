"""Step mode of the sequential donor (config "sequential": {"mode": "step", ...}; serve/sequential.py holds the other modes).

One response, the card in turn, EVICT flow (the solo profiles: the host and the donor never hold the machine together):
  1. the host (this server's Qwen engine) streams its answer to the request's last user turn, the live trigger (serve/step_trigger.py)
     is evaluated on its stream;
  2. when the trigger fires the host's decode is STOPped and its text so far is the prefix;
  3. the host is UNLOADED through its own unload (RAM and card share go back to the machine);
  4. the donor starts on demand (serve/donor_start.py, config "donor_launch") with the store and cap computed from /proc/meminfo at
     that moment; its profile (config "donor_profiles", "solo") gives its arguments and env; it is waited for until its health
     answers with its model name;
  5. the donor gets the last user turn, the step before this reply (previous_step) and the prefix as its assistant prefix (field
     strata_assistant_prefix); its text is cut by
     the donor step rule (serve/step_trigger.donor_step_end; the donor's own end when its trace is not readable, recorded as a
     substitution);
  6. the donor is STOPped by its exact PIDs, BEFORE the host's continuation: the server starts the unloaded host again on that request
     and the host continues from its prefix + the donor's cut text to the end.
A failure in any part: the client gets what was streamed and an error event; the donor is stopped; the host is reloaded if it was
unloaded (the host never stays unloaded after a failed step). Each step is written as a JSON record in config "record_dir".
"""
from __future__ import annotations

import contextlib
import json
import os
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

from serve import donor_start as DS
from serve import state_gate as SG
from serve import step_trigger as ST
from serve.frontend import CALL_END, CALL_START

# DeepSeek writes a call in its own DSML markup, with one bar or two around the token. Left in, it reaches the client as plain text,
# the host continues in the same form, and the turn ends with no call made.
DONOR_CALL_STARTS = ("<\uff5cDSML\uff5c", "<\uff5c\uff5cDSML\uff5c")
from serve.donor_view import DonorView
from serve.sequential import DEFAULT_DONOR_SAMPLING, HandoffFailed, last_user_text, meminfo_mib

def routes_to_step(seq, req: dict, step_header) -> bool:
    """Does this chat request go through the step flow?  A request naming the donor does; with all_requests every client request does
    except the host's own loopback part (its X-Strata-Step token) and a request that does not stream (the step answers as an event
    stream). A tool-using agent (Pi, Claude Code, ...) steps too: the host's tool calls pass through to it and end the step."""
    if seq.is_donor(req):
        return True
    return bool(getattr(seq, "steps_every_request", False) and req.get("stream") is True
                and step_header != getattr(seq, "loop_token", None))


def thinking_off(body: dict) -> dict:
    """A copy of a chat request with thinking off: the chat template's enable_thinking false (both servers read it) and no
    reasoning_effort (the page's level would turn thinking on again)."""
    out = dict(body)
    out.pop("reasoning_effort", None)
    out.pop("reasoning", None)
    ctk = dict(out.get("chat_template_kwargs") or {})
    ctk["enable_thinking"] = False
    out["chat_template_kwargs"] = ctk
    return out


REMOVED_KEEP = 300      # the most loop stretches remembered
REMOVED_MIN = 30        # a stretch shorter than this (characters) is not worth removing: it could be ordinary text
DEFAULT_HOST_MAX_TOKENS = 8000     # the host's stream budget per part (the calibration streams: 8000 tokens)
DEFAULT_TIMEOUT_S = 3600.0
TEXT_FIELDS = ("reasoning_content", "reasoning", "content")


def _log(msg: str) -> None:
    print(f"[strata] step: {msg}", flush=True)


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return int(out[0]) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _sse(obj) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


class StepConfig:
    """The "sequential" object of a step-mode config, checked."""

    def __init__(self, cfg: dict):
        if not isinstance(cfg, dict):
            raise ValueError('"sequential" must be an object')

        def text(key: str, default=None):
            v = cfg.get(key, default)
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f'"sequential".{key} must be a non-empty string')
            return v.strip()

        def absolute(key: str):
            v = cfg.get(key)
            if v is None:
                return None
            v = text(key)
            if not os.path.isabs(v):
                raise ValueError(f'"sequential".{key} must be an absolute path')
            return v

        self.model = text("model")                               # the request's "model" that names the donor
        self.donor_url = text("donor_url").rstrip("/")
        if not self.donor_url.startswith(("http://", "https://")):
            raise ValueError('"sequential".donor_url must start with http:// or https://')
        self.donor_key = cfg.get("donor_key") or None
        self.host_url = (cfg.get("host_url") or "http://127.0.0.1:8095").rstrip("/")
        self.host_key = cfg.get("host_key") or None              # the loopback request of the host's part
        self.host_model = text("host_model", "q")
        self.host_max_tokens = int(cfg.get("host_max_tokens", DEFAULT_HOST_MAX_TOKENS))
        self.donor_trace = absolute("donor_trace")               # the donor's DS4_TRACE file (read at the donor's end)
        self.record_dir = absolute("record_dir")
        # EVICT flow: the host is unloaded at the stop point, the donor starts on demand (serve/donor_start.py) with the
        # store and cap computed from the free machine, and stops before the host's continuation reloads the host.
        self.launch_cfg = cfg.get("donor_launch")
        if self.launch_cfg is not None:
            DS.DonorLaunch(self.launch_cfg)                    # checked here (a bad launcher is a config error)
        # "all_requests": true: every client request runs the step (the host answers first, the trigger may hand off to the donor);
        # false (default): only a request that names the donor does, and the host's own requests stay plain
        if not isinstance(cfg.get("all_requests", False), bool):
            raise ValueError('"sequential".all_requests must be true or false')
        self.all_requests = cfg.get("all_requests", False)
        self.profile = text("profile", "solo")
        profiles = cfg.get("donor_profiles") or {}
        if self.launch_cfg is not None and (not isinstance(profiles, dict) or self.profile not in profiles):
            raise ValueError(f'"sequential".donor_profiles must hold the profile "{self.profile}"')
        self.profiles = {}
        for name, p in (profiles.items() if isinstance(profiles, dict) else []):
            if not isinstance(p, dict) or not isinstance(p.get("args", []), list) or not isinstance(p.get("env", {}), dict):
                raise ValueError(f'"sequential".donor_profiles.{name} must be {{"args": [...], "env": {{...}}}}')
            self.profiles[name] = {"args": [str(x) for x in p.get("args", [])],
                                   "env": {str(k): str(v) for k, v in p.get("env", {}).items()}}
        step = cfg.get("step") or {}
        if not isinstance(step, dict):
            raise ValueError('"sequential".step must be an object')
        self.trigger_thresholds = absolute_or(step.get("trigger_thresholds"), ST.TH_FILE)
        self.cap = int(step.get("cap", ST.CAP))                  # the donor's answer budget (relay CAP)
        self.win = int(step.get("win", ST.WIN))                  # the donor rule's window (relay WIN)
        self.nomic_url = (step.get("nomic_url") or ST.NOMIC_URL)
        # thinking at the hand-off and the hand-back: the donor and the host's continuation keep the state of the first part. When the text
        # so far is the host's thinking, the donor's prompt and the host's continuation end INSIDE the thinking block, so the donor
        # completes the thinking and the host carries on from where the donor left it; "think_on_handoff": false forces thinking off
        # for both (the prefix then sits in the answer position after an empty thinking block)
        self.think_on_handoff = bool(step.get("think_on_handoff", True))
        # the most hand-offs in one reply: the first part's trigger and then each continuation's (a continuation that repeats itself
        # again hands over again); 1 = the earlier behaviour (one hand-off, the continuation runs to its own end)
        self.max_handoffs = int(step.get("max_handoffs", 5))
        # a continuation that repeats itself again after a hand-off (the second loop) ends the reply instead of handing over once more: a client
        # with tools (a harness such as Pi) is asked to compact its conversation (the error says "reduce the length of the messages", which it
        # reads as a context overflow: it compacts and retries), any other client just gets the reply ended there.  False = hand over again
        # (up to max_handoffs), the earlier behaviour (21 Dec: the user's choice)
        # after the donor's part the host's continuation may think only until the server's own thinking budget closes it (reasoning_budget_tokens:
        # a short wrap-up and the end-of-thinking tag) and then writes the answer: a loop in the thinking cannot start again (21 Dec: the user's choice)
        self.answer_after_handoff = bool(step.get("answer_after_handoff", True))
        # the step before this reply (tool call and result) handed to the donor with the user's message; the most characters of each of
        # its parts (the user's choice 22 Dec; 0 = the user's message alone)
        self.prev_step_chars = int(step.get("prev_step_chars", 15000))
        if self.prev_step_chars < 0:
            raise ValueError('"sequential".step.prev_step_chars must be at least 0')
        self.fast_level = float(step.get("fast_level", 0.9))
        self.cut_level = float(step.get("cut_level", 0.5))
        self.fast_chunks = int(step.get("fast_chunks", 3))
        self.fast_chars = int(step.get("fast_chars", ST.FAST_C))
        self.fast_lines = int(step.get("fast_lines", ST.LINE_MAX))
        self.fast_copies = int(step.get("fast_copies", ST.LINE_COPIES))
        if self.fast_lines < 1 or self.fast_copies < 2:
            raise ValueError('"sequential".step: fast_lines must be at least 1 and fast_copies at least 2')
        # the fast method takes only copies back to back (its one-line, two-line and repeated-share rules are then off); similar repeats are
        # the similarity signals' job (24 Dec, the user's rule)
        self.fast_exact = bool(step.get("fast_exact", True))
        self.line_copies = int(step.get("line_copies", ST.ONE_COPIES))
        self.line_window = int(step.get("line_window", ST.ONE_WINDOW))
        if self.line_copies < 2 or self.line_window < self.line_copies:
            raise ValueError('"sequential".step: line_copies must be at least 2 and line_window at least line_copies')
        self.pair_copies = int(step.get("pair_copies", ST.PAIR_COPIES))
        self.pair_window = int(step.get("pair_window", ST.PAIR_WINDOW))
        if self.pair_copies < 2 or self.pair_window < 2 * self.pair_copies:
            raise ValueError('"sequential".step: pair_copies must be at least 2 and pair_window at least twice pair_copies')
        if self.fast_chars < 1:
            raise ValueError('"sequential".step: fast_chars must be at least 1')
        if not (0 < self.fast_level <= 1) or self.fast_chunks < 1 or not (0 < self.cut_level <= 1):
            raise ValueError('"sequential".step: fast_level and cut_level must be in (0, 1] and fast_chunks at least 1')
        self.end_on_second_loop = bool(step.get("end_on_second_loop", False))
        # compacting did not stop it (22 Dec: Pi compacted and both models looped again), and the user wants neither a compact nor a stop: both are
        # opt-in.  The default is that the thinking is closed after the donor's part (answer_after_handoff), the loop is taken out of the history
        # (_clean_history) and a loop that still comes back hands over again (up to max_handoffs)
        self.compact_on_second_loop = bool(step.get("compact_on_second_loop", False))
        if self.max_handoffs < 1:
            raise ValueError('"sequential".step.max_handoffs must be at least 1')
        # a repeated loop gets the donor more room: from the 2nd hand-off on its part is later_cap_factor times the step cap, and from
        # hand-off number donor_completes_from on the donor completes the reply to its own end (no hand-back); 0 = never complete.
        # Both are the user's own choice (21 Dec), not measured values; adjustable in the DeepSeek Model settings
        self.later_cap_factor = float(step.get("later_cap_factor", 2))
        self.donor_completes_from = int(step.get("donor_completes_from", 3))
        if self.later_cap_factor < 1 or self.donor_completes_from < 0:
            raise ValueError('"sequential".step: later_cap_factor must be at least 1 and donor_completes_from at least 0')
        self.donor_timeout_s = float(cfg.get("donor_timeout_s", DEFAULT_TIMEOUT_S))
        self.donor_sampling = dict(DEFAULT_DONOR_SAMPLING)
        block = cfg.get("donor_sampling") or {}
        if not isinstance(block, dict):
            raise ValueError('"sequential".donor_sampling must be an object')
        self.donor_sampling.update({k: v for k, v in block.items() if v is not None})


def absolute_or(v, default):
    if v is None:
        return default
    if not isinstance(v, str) or not os.path.isabs(v):
        raise ValueError('"sequential".step.trigger_thresholds must be an absolute path')
    return v


def _message_text(content) -> str:
    """A message's text: a string, or the text parts of a list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def previous_step(req: dict, limit: int) -> str:
    """The step before this reply, as plain text for the donor: the history's last assistant message (its text and tool calls) and
    the tool results that followed it.  "" when there is none or limit is 0.  A text, a call's arguments or the results longer than
    limit keep their END (outcomes and errors are usually there).  The assistant's thinking is left out."""
    msgs = [m for m in req.get("messages") or [] if isinstance(m, dict)]
    at = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "assistant"), None)
    if at is None or limit <= 0:
        return ""

    def end(text: str) -> str:
        return text if len(text) <= limit else "[earlier part left out]\n" + text[-limit:]

    out = []
    said = _message_text(msgs[at].get("content")).strip()
    if said:
        out.append(end(said))
    for call in msgs[at].get("tool_calls") or []:
        fn = call.get("function") if isinstance(call, dict) else None
        if isinstance(fn, dict):
            args = fn.get("arguments")
            out.append(f"Tool call: {fn.get('name')}\n" + end(args if isinstance(args, str) else json.dumps(args)))
    results = []
    for m in msgs[at + 1:]:
        if m.get("role") != "tool":
            break
        results.append(_message_text(m.get("content")))
    if results:
        out.append("Tool result:\n" + end("\n".join(results)))
    return "\n\n".join(out)


class Gate:
    """Who may use the machine.  Chats on the host share it; a hand-off (the host unloaded, the donor loaded) takes it alone.  A waiting
    hand-off keeps new chats out, so it cannot be starved.  `mine` is one request's ticket: None, "shared" or "alone"."""

    def __init__(self, cond: threading.Condition):
        self.cond, self.shared, self.alone = cond, 0, False

    def enter(self, timeout: float) -> str:
        with self.cond:
            if not self.cond.wait_for(lambda: not self.alone, timeout=timeout):
                raise HandoffFailed("the donor is still writing; try again when it has finished")
            self.shared += 1
        return "shared"

    def upgrade(self, ticket: list, timeout: float):
        """Shared -> alone.  A generator: it yields about once a second while it waits for the other chats to end.  This request stops
        counting as a sharer first, so two chats that both want a hand-off do not wait for each other."""
        if ticket[0] == "alone":
            return
        deadline = time.monotonic() + timeout
        with self.cond:
            if ticket[0] == "shared":
                self.shared -= 1
                ticket[0] = None
                self.cond.notify_all()
        claimed = False
        try:
            while True:
                with self.cond:
                    if not claimed and not self.alone:
                        self.alone = claimed = True
                    if claimed and self.shared == 0:
                        ticket[0] = "alone"
                        return
                    self.cond.wait(1.0)
                if time.monotonic() > deadline:
                    raise HandoffFailed("the other chats did not end: the hand-off could not take the machine")
                yield
        finally:
            if claimed and ticket[0] != "alone":
                with self.cond:
                    self.alone = False
                    self.cond.notify_all()

    def try_upgrade(self, ticket: list) -> bool:
        with self.cond:
            if ticket[0] == "shared" and not self.alone and self.shared == 1:
                self.shared, self.alone, ticket[0] = 0, True, "alone"
            return ticket[0] == "alone"

    def downgrade(self, ticket: list) -> None:
        with self.cond:
            if ticket[0] == "alone":
                self.alone, ticket[0] = False, "shared"
                self.shared += 1
                self.cond.notify_all()

    def leave(self, ticket: list) -> None:
        with self.cond:
            if ticket[0] == "alone":
                self.alone = False
            elif ticket[0] == "shared":
                self.shared -= 1
            ticket[0] = None
            self.cond.notify_all()


KEEPALIVE = b": waiting for the other chat\n\n"     # an SSE comment: the client ignores it; a closed client makes the write fail


class StepMode:
    """The step donor mode for one server. `host` is serve/sequential.ServiceHost (stop, unload, load, monitor, busy)."""

    def _thresholds(self, cfg: StepConfig) -> dict:
        return {**self._base_th, "S_REPEAT": cfg.fast_level, "S_REPEAT_CHUNKS": cfg.fast_chunks, "S_REPEAT_CHARS": cfg.fast_chars, "LINE_MAX": cfg.fast_lines, "LINE_COPIES": cfg.fast_copies, "ONE_COPIES": cfg.line_copies, "PAIR_COPIES": cfg.pair_copies, "PAIR_WINDOW": cfg.pair_window, "ONE_WINDOW": cfg.line_window, "S_CUT": cfg.cut_level, "FAST_EXACT": cfg.fast_exact}

    def reconfigure(self, seq_cfg: dict) -> None:
        """The saved step and sampling settings, taken up by the running server (POST /donor/settings): checked as at start, used
        from the next read of each."""
        cfg = StepConfig(seq_cfg)
        self.cfg, self.th = cfg, self._thresholds(cfg)

    def __init__(self, cfg: StepConfig, host, th: dict):
        self.cfg, self.host = cfg, host
        # the fast repeat path's own level and run length for this server: a much higher share than the reference streams' highest value and
        # more than two chunks in a row (22 Dec: the user's choice after a hand-off fired on structured text; Pi's own long replies: real loops
        # sit at 0.5-0.85 for several chunks, isolated spikes of 0.25-0.5 were ordinary text)
        self._base_th = th
        self.th = self._thresholds(cfg)
        self.cond = threading.Condition()
        self.gate = Gate(self.cond)
        self._seq_lock = threading.Lock()
        self._removed_lock = threading.RLock()
        self._open = []                    # the loopback requests (the host's, the donor's) that are being read now
        self._removed = self._load_removed()   # the stretches cut out of replies because they were loops: (field, text), newest last
        self._open_lock = threading.Lock()
        self.seq = self._last_record()      # a restart continues the numbering: it never writes over an earlier record
        self.loop_token = secrets.token_urlsafe(24)   # marks the host's loopback request of a step (not a client's)
        self.view = DonorView(cfg.donor_url, cfg.donor_key, host.monitor)
        self.launch = DS.DonorLaunch(cfg.launch_cfg) if cfg.launch_cfg is not None else None
        self.steps_every_request = cfg.all_requests           # serve/server.py: routes every client request here (not the host's loopback part)

    @property
    def writing(self) -> bool:
        return self.gate.alone                        # a hand-off has the machine

    # ---- the server's hooks (the same names as serve/sequential.Sequential) ------------------------------------------------
    def is_donor(self, req: dict) -> bool:
        return req.get("model") == self.cfg.model

    host_context_fn = None          # serve/server.py: () -> the host's --max-context (the donor starts with the same context length)

    def _host_context(self):
        try:
            return int(self.host_context_fn()) if self.host_context_fn else None
        except (TypeError, ValueError):
            return None

    def _between_turns(self) -> None:
        """The Monitor's Load / Unload of the donor: refused while a turn is in flight (the host decodes or the donor writes)."""
        if self.view.thread is not None or self.host.busy():
            raise HandoffFailed("a turn is in flight: the donor loads or unloads between turns")

    def load_donor(self) -> dict:
        """POST /donor/load: Qwen unloads first (its own unload, waited for), then the donor starts on its solo profile with the store and
        cap computed from this PC's free memory.  Returns the start record (the donor's health answered its model name)."""
        if self.launch is None:
            raise HandoffFailed('the donor has no "donor_launch": it cannot start on demand')
        self._between_turns()
        r = self.host.unload()
        if r not in ("unloaded", "not loaded"):
            raise HandoffFailed(f"the host did not unload ({r}): the donor did not start; the host is unchanged")
        mem = meminfo_mib()
        if "MemAvailable" not in mem or "MemTotal" not in mem:
            raise HandoffFailed("/proc/meminfo cannot be read: the donor store cannot be sized")
        store, cap = DS.solo_store_cap(mem)
        prof = self.cfg.profiles[self.cfg.profile]
        _log(f"donor LOAD (by the Monitor): host unloaded, starting the {self.cfg.profile!r} profile")
        return self.launch.start(prof["args"], prof["env"], store, cap, settings=self._saved_settings(), context=self._host_context())

    def _saved_settings(self) -> dict:
        """The DeepSeek section's saved settings (the server reads them from the run config), or {} when none is wired."""
        fn = getattr(self, "settings_fn", None)
        return (fn() if fn else {}) or {}

    def unload_donor(self) -> dict:
        """POST /donor/unload: the donor stops by its exact PIDs.  Qwen reloads at the next chat request, as it does today."""
        if self.launch is None:
            raise HandoffFailed('the donor has no "donor_launch": nothing was started by this host')
        self._between_turns()
        _log("donor UNLOAD (by the Monitor)")
        return self.launch.stop()

    def before_host_request(self, req: dict) -> None:
        with self.cond:
            if not self.cond.wait_for(lambda: not self.writing, timeout=self.cfg.donor_timeout_s):
                raise HandoffFailed("the donor is still writing; try again when it has finished")

    def _held(self, ticket: list, inner):
        """The request's place at the gate, given back however its stream ends (also when it is closed before its first piece)."""
        try:
            yield b""
            yield from inner
        finally:
            self.gate.leave(ticket)

    def serve_donor(self, req: dict):
        """A request that names the donor: returns (content type, iterator of SSE bytes). Refusals before the answer raise HandoffFailed."""
        if "strata_assistant_prefix" in req:
            raise HandoffFailed('the donor request carries "strata_assistant_prefix": refused (the step builds the prefix itself)')
        last_user_text(req)
        ticket = [self.gate.enter(self.cfg.donor_timeout_s)]
        lines = self._held(ticket, self._run(req, ticket))
        next(lines)                                       # started: close() now reaches its finally
        return "text/event-stream", lines

    # ---- the loopback host stream ------------------------------------------------------------------------------------------
    def _host_body(self, req: dict, prefix: str | None, inside_think: bool = True) -> dict:
        b = dict(req)
        b["model"] = self.cfg.host_model
        b["stream"] = True
        if not prefix:                                    # the first part has the stream budget; the continuation runs to its own end
            b.setdefault("max_tokens", self.cfg.host_max_tokens)
        b.setdefault("strata_memory", False)
        b.setdefault("strata_mcp", False)
        b.pop("strata_assistant_prefix", None)
        if prefix:
            b["strata_assistant_prefix"] = prefix
            # The continuation has no token budget of its own: the client's max_tokens was sized for a fresh reply, and with the whole chat
            # plus the written text as the prompt it can exceed the context (the server then refuses with 400: "prompt 233088 + max tokens
            # 32000 exceeds the context").  Without one the server gives the continuation the room that is left.
            b.pop("max_tokens", None)
            b.pop("max_completion_tokens", None)
            if not (self.cfg.think_on_handoff and inside_think):   # forced off, or the text so far is already the answer
                b = thinking_off(b)
            elif self.cfg.answer_after_handoff:                    # still inside the thinking: it closes after one more token, the answer follows
                b["reasoning_budget_tokens"] = 1
        return b

    # ---- loops are taken out of the history ---------------------------------------------------------------------------------
    def _removed_path(self):
        return os.path.join(self.cfg.record_dir, "removed.json") if self.cfg.record_dir else None

    def _last_record(self) -> int:
        """The highest step_NNN.json already in record_dir (0 without one)."""
        try:
            names = os.listdir(self.cfg.record_dir) if self.cfg.record_dir else []
        except OSError:
            return 0
        nums = [n[5:-5] for n in names if n.startswith("step_") and n.endswith(".json")]
        return max((int(n) for n in nums if n.isdigit()), default=0)

    def _load_removed(self) -> list:
        p = self._removed_path()
        try:
            with open(p, encoding="utf-8") as f:
                return [(str(a), str(b)) for a, b in json.load(f)][-REMOVED_KEEP:]
        except (OSError, ValueError, TypeError, AttributeError):
            return []

    def _remember_removed(self, pieces: list, keep_chars: int, rec: dict | None = None) -> None:
        with self._removed_lock:
            self._remember_removed_locked(pieces, keep_chars, rec)

    def _remember_removed_locked(self, pieces: list, keep_chars: int, rec: dict | None) -> None:
        """pieces: [(field, text)] as the client received them; the first keep_chars characters stay, the rest was a loop the models were not
        handed.  The client keeps what it was sent and sends it back with its next request: _clean_history takes the same stretches out of that."""
        gone, pos, found = {}, 0, []
        for field, text in pieces:
            end = pos + len(text)
            if end > keep_chars:
                part = text[max(0, keep_chars - pos):]
                gone[field] = gone.get(field, "") + part
            pos = end
        for field, text in gone.items():
            if len(text.strip()) >= REMOVED_MIN and (field, text) not in self._removed:
                self._removed.append((field, text))
                found.append(len(text))
        if not found:
            return
        del self._removed[:-REMOVED_KEEP]
        if rec is not None:
            rec.setdefault("loop_removed_chars", []).extend(found)
        p = self._removed_path()
        if p:
            try:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(self._removed, f, ensure_ascii=False)
            except OSError as e:
                _log(f"removed.json not written: {e}")

    def _clean_history(self, req: dict, rec: dict) -> dict:
        """The request with the remembered loop stretches taken out of its assistant messages, so no model reads an earlier loop again."""
        msgs = req.get("messages")
        if not self._removed or not isinstance(msgs, list):
            return req
        count = 0

        def clean(v):
            nonlocal count
            if isinstance(v, str):
                for _field, seg in list(self._removed):
                    if seg in v:
                        v = v.replace(seg, "")
                        count += 1
                return v
            if isinstance(v, list):
                return [clean(x) for x in v]
            if isinstance(v, dict):
                return {k: (clean(x) if k in ("content", "text", "thinking", "reasoning", "reasoning_content") else x) for k, x in v.items()}
            return v

        out = [clean(m) if isinstance(m, dict) and m.get("role") == "assistant" else m for m in msgs]
        if count:
            rec["history_cleaned"] = count
            _log(f"history cleaned: {count} earlier loop stretch(es) taken out of the assistant messages")
            return {**req, "messages": out}
        return req

    @contextlib.contextmanager
    def _tracked(self, resp):
        with self._open_lock:
            entry = (threading.get_ident(), resp)
            self._open.append(entry)
        try:
            yield resp
        finally:
            with self._open_lock:
                if entry in self._open:
                    self._open.remove(entry)

    def client_gone(self, owner: int | None = None) -> None:
        """The client hung up (Esc, Ctrl+C, a closed tab): the requests this step has open are closed now - the host's prompt read and the
        donor's are cancelled by their own server when their connection drops - and the step ends through its cleanup (the donor is
        stopped, the host loaded again).  Without it a step blocked on a prompt read saw the hang-up only at its next write."""
        with self._open_lock:
            open_now = [r for who, r in self._open if owner is None or who == owner]
        for resp in open_now:
            try:
                resp.fp.raw._sock.shutdown(socket.SHUT_RDWR)    # wakes a read blocked on it
            except (AttributeError, OSError):
                pass
            try:
                resp.close()
            except OSError:
                pass
        if open_now:
            _log(f"the client hung up: {len(open_now)} open request(s) closed")

    def _host_stream(self, body: dict):
        """Yields (t, finish_reason, field, text) per SSE event of the host's loopback request; t from the request start."""
        # X-Strata-Page: the host's part is part of the one client request, so the API chat view does not list it again
        headers = {"Content-Type": "application/json", "X-Strata-Step": self.loop_token, "X-Strata-Page": "1"}
        if self.cfg.host_key:
            headers["Authorization"] = "Bearer " + str(self.cfg.host_key)
        req = urllib.request.Request(self.cfg.host_url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
        t0 = time.perf_counter()
        try:
            resp = urllib.request.urlopen(req, timeout=DEFAULT_TIMEOUT_S)
        except urllib.error.HTTPError as e:
            raise HandoffFailed(f"the host refused the request: HTTP {e.code} {e.read(300).decode('utf-8', 'replace')}") from None
        except OSError as e:
            raise HandoffFailed(f"the host did not answer ({type(e).__name__}: {e})") from None
        with resp, self._tracked(resp):
            for line in resp:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                try:
                    ch = (json.loads(line[5:]).get("choices") or [{}])[0]
                except ValueError:
                    continue
                d = ch.get("delta") or {}
                if d.get("tool_calls"):                     # a tool call is not text: it passes through to the client unchanged
                    yield round(time.perf_counter() - t0, 4), ch.get("finish_reason"), "tool_calls", json.dumps(d["tool_calls"])
                    continue
                field = next((f for f in TEXT_FIELDS if d.get(f)), None)
                text = d.get(field) if field else ""
                yield round(time.perf_counter() - t0, 4), ch.get("finish_reason"), field or "content", text or ""

    # ---- the donor ----------------------------------------------------------------------------------------------------------
    def _donor_message(self, req: dict) -> str:
        """The user turn the donor reads: the user's last message, after the step before this reply when there is one."""
        last = last_user_text(req)
        before = previous_step(req, self.cfg.prev_step_chars)
        if before:                                        # the user's message alone is often "continue": give the step it follows
            last = f"For context, the step just before this reply (already done):\n\n{before}\n\nThe user's message:\n{last}"
        return last

    def _donor_fits(self, req: dict, prefix: str) -> bool:
        """Can the donor take this hand-off: its message, the text so far and its step cap within its context?  Counted with the
        host's tokenizer (the donor's own is not loaded).  A request that cannot fit (a harness's compaction carries the whole
        history in one message) stays with the host: handing it over would only fail.  True when it cannot be counted."""
        count = getattr(self.host, "prompt_ids", None)
        context = self._saved_settings().get("max_context") or self._host_context()
        if count is None or not context:
            return True
        try:
            n = sum(len(count({"messages": [{"role": "user", "content": t}]})) for t in (self._donor_message(req), prefix) if t)
        except Exception as e:                            # a count that fails must not switch the hand-off off
            _log(f"the donor's input could not be counted ({type(e).__name__}: {e}): handing over as usual")
            return True
        if n + self.cfg.cap < int(context):
            return True
        _log(f"no hand-off: the donor would read about {n} tokens and its context is {context}; the host goes on")
        return False

    def _donor_stream(self, req: dict, prefix: str, rec: dict, inside_think: bool = True, cap: int | None = None):
        """The donor's answer to the last user turn from the prefix: returns (events [(t, field, text)], finish, t_first)."""
        events = []
        gen = self._donor_events(req, prefix, rec, inside_think, cap)
        try:
            while True:
                events.append(next(gen))
        except StopIteration as e:
            finish, t_first = e.value
        return events, finish, t_first

    def _donor_events(self, req: dict, prefix: str, rec: dict, inside_think: bool = True, cap: int | None = None):
        """The same as a generator: yields (t, field, text) as the donor writes each piece; returns (finish, t_first)."""
        last = self._donor_message(req)
        body = {"model": self.cfg.model, "messages": [{"role": "user", "content": last}],
                "strata_assistant_prefix": prefix, "max_tokens": cap if cap else self.cfg.cap, "stream": True,
                "stop": [CALL_START, *DONOR_CALL_STARTS]}   # the donor has no tool list: its part ends where it would start a call (the host's
                                                             # marker or its own); the host makes the real one
        if not (self.cfg.think_on_handoff and inside_think):   # the donor's part is the answer, not more thinking
            body = thinking_off(body)
            body["thinking"] = {"type": "disabled"}           # the DeepSeek server's own spelling
        for k, v in self.cfg.donor_sampling.items():
            if body.get(k) is None:
                body[k] = v
        headers = {"Content-Type": "application/json"}
        if self.cfg.donor_key:
            headers["Authorization"] = "Bearer " + str(self.cfg.donor_key)
        r = urllib.request.Request(self.cfg.donor_url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
        t0 = time.perf_counter()
        try:
            resp = urllib.request.urlopen(r, timeout=self.cfg.donor_timeout_s)
        except urllib.error.HTTPError as e:
            raise HandoffFailed(f"the donor refused the request: HTTP {e.code} {e.read(300).decode('utf-8', 'replace')}") from None
        except OSError as e:
            raise HandoffFailed(f"the donor did not answer the request ({type(e).__name__}: {e})") from None
        finish, t_first, seen_done = None, None, False
        with resp, self._tracked(resp):
            for line in resp:
                if b"[DONE]" in line:
                    seen_done = True
                    continue
                if not line.startswith(b"data:"):
                    continue
                try:
                    ch = (json.loads(line[5:]).get("choices") or [{}])[0]
                except ValueError:
                    continue
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta") or {}
                field = next((f for f in TEXT_FIELDS if d.get(f)), None)
                if field:
                    if t_first is None:
                        t_first = round(time.perf_counter() - t0, 4)
                        rec["donor"]["first_event_s"] = t_first
                        rec["donor"]["mid_gpu_mib"] = gpu_used_mib()
                    yield round(time.perf_counter() - t0, 4), field, d[field]
        if not seen_done:
            raise HandoffFailed("the donor ended the answer before its end (no [DONE])")
        return finish, t_first

    def _trace_size(self) -> int:
        try:
            return os.path.getsize(self.cfg.donor_trace) if self.cfg.donor_trace else 0
        except OSError:
            return 0

    def _trace_from(self, off: int) -> bytes | None:
        if not self.cfg.donor_trace:
            return None
        try:
            with open(self.cfg.donor_trace, "rb") as f:
                f.seek(off)
                return f.read()
        except OSError:
            return None

    # ---- one step -------------------------------------------------------------------------------------------------------------
    def _run(self, req: dict, ticket: list):
        with self._seq_lock:
            self.seq += 1
            seq = self.seq
        rec = {"seq": seq, "started": time.time(), "donor": {}, "host_part1": {}, "host_part2": {},
               "step_rule": None, "error": None, "mem": {}, "unloaded": False, "outcome": None}
        field = "content"
        try:
            for piece in self._run_inner(req, rec, ticket):
                yield piece
        except HandoffFailed as e:
            rec["error"] = str(e)
            _log(f"failed: {e}")
            yield _sse({"error": {"type": "server_error", "message": str(e)}})
        except Exception as e:                                # a bug or an unexpected exit: the same clean failure
            rec["error"] = f"{type(e).__name__}: {e}"
            _log(f"failed: {rec['error']}")
            yield _sse({"error": {"type": "server_error", "message": rec["error"]}})
        finally:
            # the donor and the host's load belong to whoever has the machine alone; a chat beside others leaves them as they are
            if self.gate.try_upgrade(ticket):
                self._cleanup(rec)
            self._write_record(rec)

    def _cleanup(self, rec: dict) -> None:
        self.view.stop()
        if self.launch is not None and self.launch.running():
            try:
                rec.setdefault("donor_stop", []).append(self.launch.stop())
            except Exception as e:
                rec["error"] = (rec.get("error") or "") + f"; the donor stop failed: {e}"
                _log(rec["error"])
        if rec.get("unloaded") and not rec.get("reloaded"):   # the host never stays unloaded after a failed step
            t = time.perf_counter()
            try:
                r = self.host.load()
                rec["reloaded"] = True
                rec["cleanup_reload"] = {"ms": round((time.perf_counter() - t) * 1000), "reply": r}
                _log(f"cleanup reload of the host: {r}")
            except Exception as e:
                rec["error"] = (rec.get("error") or "") + f"; the host reload after the failure was refused: {e}"
                _log(rec["error"])
        try:
            self.host.monitor({"active": False})
        except Exception as e:
            _log(f"donor pins not cleared: {e}")

    def _write_record(self, rec: dict) -> None:
        if not self.cfg.record_dir:
            return
        try:
            os.makedirs(self.cfg.record_dir, exist_ok=True)
            with open(os.path.join(self.cfg.record_dir, f"step_{rec['seq']:03d}.json"), "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1)
        except OSError as e:
            _log(f"record not written: {e}")

    def _run_inner(self, req: dict, rec: dict, ticket: list):
        cfg = self.cfg
        req = self._clean_history(req, rec)
        t_start = time.perf_counter()
        rec["mem"]["start_gpu_mib"] = gpu_used_mib()
        trig = ST.Trigger(self.th, emb=lambda texts: ST.embed(texts, cfg.nomic_url))
        parts, finish, fired = [], None, None
        THINK = ("reasoning_content", "reasoning")
        p1 = rec["host_part1"]
        p1["first_event_s"] = None
        gate, by_state = SG.StateGate.from_env(), False     # opt-in (STRATA_STATE_GATE); None leaves the step as it was
        gen = self._host_stream(self._host_body(req, None))
        tool_called = False
        armed = True                                        # False once a hand-off was found too big for the donor
        for t, fin, field, text in gen:
            finish = fin or finish
            if not text:
                continue
            if field == "tool_calls":                       # the host calls a tool: forward it; no trigger, no donor
                tool_called = True
                yield _sse(_tool_delta(req, text))
                continue
            if p1["first_event_s"] is None:
                p1["first_event_s"] = t
            parts.append((field, text))
            yield _sse(_delta(req, field, text))
            if armed and not tool_called and trig.add(t, text):
                if self._donor_fits(req, "".join(x[1] for x in parts)):
                    fired = trig.fired
                    break
                armed = False
            if armed and not tool_called and gate is not None and gate.poll():
                if self._donor_fits(req, "".join(x[1] for x in parts)):
                    fired, by_state = max(1, len(trig.rows)), True
                    _log(f"state gate fired at sample {gate.fired} (mean change rate above {gate.level})")
                    break
                armed = False
        gen.close()
        if gate is not None:
            gate.poll()
            rec["state_gate"] = {**gate.report(), "handed_over": by_state}
        if tool_called:
            rec["outcome"] = "tool_call"
            _log("the host called a tool: its stream ends with the tool call (no donor)")
            yield _sse(_finish_chunk(req, finish if finish and finish != "stop" else "tool_calls"))
            yield b"data: [DONE]\n\n"
            return
        if not by_state and armed and fired is None and trig.final() and self._donor_fits(req, "".join(x[1] for x in parts)):
            fired = trig.fired
        qwen_text = "".join(x[1] for x in parts)
        p1.update({"tokens": len(parts), "chars": len(qwen_text), "finish": finish, "total_s": round(time.perf_counter() - t_start, 3)})
        rec["trigger"] = {"fired": fired, "rows": trig.rows[max(0, (fired or 1) - 1):(fired or 0) + 1] if fired else None,
                          "pair_th": self.th}
        if fired is None:
            if finish != "stop":
                _log("the host's stream ended without the trigger and without a stop")
            rec["outcome"] = "host_only"
            _log(f"trigger did not fire: host only ({len(parts)} parts, finish {finish})")
            yield _sse(_finish_chunk(req, "stop"))
            yield b"data: [DONE]\n\n"
            return
        # the models are handed the text BEFORE the repetition: a prefix that ends in a loop is continued as a loop (the client has already
        # been sent the whole text; only the models' view is trimmed)
        qwen_full = qwen_text
        full_len = len(qwen_text)
        if not by_state:                                    # a state hand-off has no repetition to cut off
            qwen_text = ST.trim_to_boundary(qwen_text, ST.loop_start(trig.rows, fired, self.th.get("S_CUT"), qwen_text))
        qwen_text = ST.cut_open_call(qwen_text, CALL_START, CALL_END)
        rec["trigger"]["trimmed"] = {"from_chars": full_len, "to_chars": len(qwen_text)}
        self._remember_removed(parts, len(qwen_text), rec)
        _log(f"trigger fired at chunk {fired}: prefix {full_len} chars, {len(qwen_text)} before the repetition")
        rec["outcome"] = "stepped"
        round_i = 0
        inside_closed = False              # becomes true once a continuation has written answer text
        while True:
            # the machine is taken alone: the other chats end their replies first
            t_gate = time.perf_counter()
            for _ in self.gate.upgrade(ticket, self.cfg.donor_timeout_s):
                yield KEEPALIVE
            rec["gate_wait_s"] = round(time.perf_counter() - t_gate, 2)
            # STOP the host's decode, take its text so far
            self.host.stop()
            t_wait = time.perf_counter()
            while self.host.busy():
                if time.perf_counter() - t_wait > 120:
                    raise HandoffFailed("the host's decode did not end after STOP")
                time.sleep(0.05)
            rec["stop_wait_s"] = round(time.perf_counter() - t_wait, 3)
            # EVICT: the host (Qwen) goes through its own unload: its RAM and its card share go back to the machine
            t = time.perf_counter()
            r = self.host.unload()
            while r == "busy" and time.perf_counter() - t < self.cfg.donor_timeout_s:   # a request from outside the step is ending
                time.sleep(0.5)
                yield KEEPALIVE
                r = self.host.unload()
            rec["evict"] = {"unload": {"ms": round((time.perf_counter() - t) * 1000), "reply": r}}
            _log(f"host UNLOAD: {r}")
            if r not in ("unloaded", "not loaded"):
                raise HandoffFailed(f"the host did not unload ({r}): the donor did not start; the host is unchanged")
            rec["unloaded"] = True
            rec["reloaded"] = False              # every unload needs its own reload (a later round must not inherit an earlier round's)
            rec["mem"]["after_unload_gpu_mib"] = gpu_used_mib()
            self.host.monitor({"active": True, "phase": "read"})
            self.view.start()
            # the donor starts on demand with the store and cap computed from the free machine at this moment
            if self.launch is None:
                raise HandoffFailed('the donor has no "donor_launch": it cannot start on demand')
            mem = meminfo_mib()
            if "MemAvailable" not in mem or "MemTotal" not in mem:
                raise HandoffFailed("/proc/meminfo cannot be read: the donor store cannot be sized")
            store, cap = DS.solo_store_cap(mem)
            prof = self.cfg.profiles[self.cfg.profile]
            rec["evict"]["meminfo_mib"] = mem
            rec["evict"]["store_gb"], rec["evict"]["cap_mib"], rec["evict"]["profile"] = store, cap, self.cfg.profile
            t = time.perf_counter()
            rec["donor_start"] = self.launch.start(prof["args"], prof["env"], store, cap, settings=self._saved_settings(), context=self._host_context())
            rec["donor_start"]["wall_s"] = round(time.perf_counter() - t, 2)
            rec["mem"]["after_donor_start_gpu_mib"] = gpu_used_mib()
            _log(f"donor up: {rec['donor_start']}")
            trace_off = self._trace_size()
            # the donor's pieces reach the client as the donor writes them when no step rule will cut them (no donor trace configured: the
            # cut text is the whole text); with a trace they are held until the rule has said where the step ends
            live = not self.cfg.donor_trace
            live_field = parts[0][0] if parts else "content"
            events, dfin, t_first = [], None, None
            # inside the thinking block while every piece so far is thinking: then the donor and the continuation carry on in it
            inside_think = bool(parts) and all(f in THINK for f, _ in parts) and not inside_closed
            complete = self.cfg.donor_completes_from > 0 and round_i + 1 >= self.cfg.donor_completes_from
            if complete:                                       # the donor completes the reply: its budget is the rest of the window
                cap_r = int(self._host_context() or 131072)
            else:
                cap_r = int(cfg.cap * (cfg.later_cap_factor if round_i >= 1 else 1))
            rec.setdefault("donor_budgets", []).append({"round": round_i + 1, "cap": cap_r, "completes": complete})
            tool_called2 = False
            dgen = self._donor_events(req, qwen_text, rec, inside_think, cap_r)
            # the donor's text is watched by the same trigger as the host's (same thresholds): a donor that goes round in circles is stopped there
            trigd = ST.Trigger(self.th, emb=lambda texts: ST.embed(texts, cfg.nomic_url))
            donor_loop = False
            try:
                while True:
                    ev = next(dgen)
                    events.append(ev)
                    if live and ev[2]:
                        yield _sse(_delta(req, live_field, ev[2]))
                    if ev[2] and trigd.add(ev[0], ev[2]):
                        donor_loop = True
                        break
            except StopIteration as e:
                dfin, t_first = e.value
                donor_loop = trigd.final()
            if donor_loop:
                dgen.close()
            rec["mem"]["after_donor_gpu_mib"] = gpu_used_mib()
            self.view.stop()
            donor_text = "".join(x[2] for x in events)
            d = rec["donor"]
            d.update({"chars": len(donor_text), "events": len(events), "finish": dfin, "prefix_chars": len(qwen_text)})
            trace = self._trace_from(trace_off)
            cut_text = donor_text
            if donor_loop:                               # the donor repeats itself: its text ends at the last line before the repetition
                pos = ST.loop_start(trigd.rows, trigd.fired, self.th.get("S_CUT"), donor_text)
                cut_text = ST.trim_to_boundary(donor_text, pos)
                rec["step_rule"] = {"substitution": "the donor repeats itself (chunk %s): its text ends before the repetition" % trigd.fired}
                d["cut_chars"] = len(cut_text)
                d["loop_chunk"] = trigd.fired
                _log(f"the donor repeats itself (chunk {trigd.fired}): {len(cut_text)} of {len(donor_text)} chars kept")
            elif not self.cfg.donor_trace:                 # no trace file configured: the step rule has nothing to read, so it is not run
                rec["step_rule"] = {"substitution": "no donor trace configured: the donor's own end"}
                d["cut_chars"] = len(cut_text)
            else:
                try:
                    if trace is None:
                        raise ValueError("the donor trace is not readable")
                    end = ST.donor_step_end(
                        [x[2] for x in events], trace, cap=cfg.cap, win=cfg.win)
                    rec["step_rule"] = end
                    cut_text = donor_text[:end["cut_char"]]
                    d["cut_chars"] = len(cut_text)
                    _log(f"donor step closed ({end['why']}) at token {end['cut_tok']}: {len(cut_text)} of {len(donor_text)} chars")
                except ValueError as e:
                    rec["step_rule"] = {"substitution": "donor's own end (the step rule did not apply): " + str(e)}
                    _log(f"step rule substitution: {e}")
            self._remember_removed([(x[1], x[2]) for x in events], len(cut_text), rec)
            # the donor stops by its exact PIDs BEFORE the host's continuation reloads the host
            t = time.perf_counter()
            rec["donor_stop"] = [self.launch.stop()]
            rec["donor_stop"][0]["ms"] = round((time.perf_counter() - t) * 1000)
            self.host.monitor({"active": False})
            field = parts[0][0] if parts else "content"
            if cut_text and not live:
                yield _sse(_delta(req, field, cut_text))
            if complete:                                       # the donor wrote the rest: no hand-back; the cleanup loads the host again
                rec["outcome"] = "donor_ended_on_loop" if donor_loop else "donor_completed"
                rec["texts"] = {"qwen_part1": qwen_full, "prefix_used": qwen_text, "donor_full": donor_text, "donor_cut": cut_text, "qwen_part2": ""}
                _log(f"hand-off {round_i + 1}: the donor completes the reply ({len(donor_text)} chars, finish {dfin})")
                break
            # the host reloads on this request (the server starts an unloaded engine) and continues from its prefix + the donor's cut text
            prefix2 = qwen_text + cut_text
            p2 = rec["host_part2"]
            t = time.perf_counter()
            p2["first_event_s"] = None
            tail, tailf, fin2 = [], [], None
            tool_called2 = False
            # the continuation is watched by its own trigger: a model that goes round in circles again after the hand-back hands over again
            # (at most step.max_handoffs hand-offs in one reply), from the text so far
            trig2 = ST.Trigger(self.th, emb=lambda texts: ST.embed(texts, cfg.nomic_url))
            again = False
            gen2 = self._host_stream(self._host_body(req, prefix2, inside_think))
            answer_started = False
            loop_ended = second_loop = False
            armed2 = True
            for tt, fin, f2, text in gen2:
                fin2 = fin or fin2
                if not text:
                    continue
                if f2 == "tool_calls":                          # the continuation calls a tool: forwarded, and the reply ends with it
                    tool_called2 = True
                    yield _sse(_tool_delta(req, text))
                    continue
                if p2["first_event_s"] is None:
                    p2["first_event_s"] = round(time.perf_counter() - t, 4)
                    rec["reloaded"] = True            # the host is up again: the other chats may run beside this continuation
                    self.gate.downgrade(ticket)
                tail.append(text)
                tailf.append((f2, text))
                if f2 not in THINK:
                    answer_started = True
                yield _sse(_delta(req, f2, text))
                if armed2 and not tool_called2 and trig2.add(tt, text):
                    if not self._donor_fits(req, prefix2 + "".join(tail)):
                        armed2 = False
                        continue
                    if cfg.end_on_second_loop or cfg.compact_on_second_loop:
                        loop_ended = second_loop = True
                    elif round_i + 1 < cfg.max_handoffs:
                        again = True
                    else:                                       # the last hand-off is used: the reply ends here, it does not loop to the limit
                        loop_ended = True
                    break
            gen2.close()
            if loop_ended and ticket[0] == "alone":   # beside other chats a bare STOP could end theirs; closing the stream ends ours
                self.host.stop()
                t_wait = time.perf_counter()
                while self.host.busy() and time.perf_counter() - t_wait < 60:
                    time.sleep(0.05)
            p2.update({"tokens": len(tail), "chars": sum(len(x) for x in tail), "finish": fin2,
                       "total_s": round(time.perf_counter() - t, 3)})
            rec["reloaded"] = True
            rec["total_s"] = round(time.perf_counter() - t_start, 3)
            rec["texts"] = {"qwen_part1": qwen_full, "prefix_used": qwen_text, "donor_full": donor_text, "donor_cut": cut_text, "qwen_part2": "".join(tail)}
            rec.setdefault("rounds", []).append({"round": round_i + 1, "donor_chars": len(cut_text), "continuation_chars": sum(len(x) for x in tail),
                                                 "handed_off_again": again, "trigger_chunk": trig2.fired if (again or loop_ended) else None,
                                                 "ended_on_loop": loop_ended})
            if again or loop_ended:                           # the continuation's own loop: its text from before the repetition stays
                tail_text0 = "".join(tail)
                keep0 = ST.cut_open_call(ST.trim_to_boundary(tail_text0, ST.loop_start(trig2.rows, trig2.fired, self.th.get("S_CUT"), tail_text0)),
                                         CALL_START, CALL_END)
                self._remember_removed(tailf, len(keep0), rec)
            compact = second_loop and cfg.compact_on_second_loop and bool(req.get("tools"))
            if loop_ended:
                rec["outcome"] = "second_loop_compact" if compact else ("second_loop_pause" if second_loop else "ended_on_loop")
                if second_loop:
                    _log(f"the continuation repeats itself (chunk {trig2.fired}) after a hand-off: "
                         + ("the client is asked to compact its conversation" if compact else "the reply ends here (paused)"))
                else:
                    _log(f"the continuation repeats itself (chunk {trig2.fired}) after the last hand-off ({cfg.max_handoffs}): the reply ends here")
            if again:
                _log(f"the continuation repeats itself (chunk {trig2.fired}): hand-off {round_i + 2}")
                tail_text = "".join(tail)
                qwen_text = prefix2 + ST.trim_to_boundary(tail_text, ST.loop_start(trig2.rows, trig2.fired, self.th.get("S_CUT"), tail_text))
                qwen_text = prefix2 + ST.cut_open_call(qwen_text[len(prefix2):], CALL_START, CALL_END)
                inside_closed = inside_closed or answer_started
                round_i += 1
                continue
            break
        if rec.get("outcome") == "second_loop_compact":
            yield _sse({"error": {"type": "invalid_request_error", "message": COMPACT_MESSAGE}})
            yield b"data: [DONE]\n\n"
            return
        yield _sse(_finish_chunk(req, "tool_calls" if tool_called2 else "stop"))
        yield b"data: [DONE]\n\n"


# a harness reads this as a context overflow ("reduce the length of the messages"), compacts its conversation and retries
COMPACT_MESSAGE = ("the reply keeps repeating itself after a hand-off to the second model: reduce the length of the messages "
                   "(compact the conversation) and try again")


def _tool_delta(req: dict, calls_json: str) -> dict:
    return {"object": "chat.completion.chunk", "model": req.get("model"),
            "choices": [{"index": 0, "delta": {"tool_calls": json.loads(calls_json)}, "finish_reason": None}]}


def _delta(req: dict, field: str, text: str) -> dict:
    return {"object": "chat.completion.chunk", "model": req.get("model"),
            "choices": [{"index": 0, "delta": {field: text}, "finish_reason": None}]}


def _finish_chunk(req: dict, reason: str) -> dict:
    return {"object": "chat.completion.chunk", "model": req.get("model"),
            "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def profile_view(cfg: StepConfig) -> dict:
    """The donor's configured profile for the About page (read-only): its name, arguments, environment, sampling and step rule.
    The donor key and the launcher's command are not part of it."""
    p = cfg.profiles.get(cfg.profile, {}) if cfg.launch_cfg is not None else {}
    env = dict(p.get("env") or {})
    mem = meminfo_mib()
    store, cap = DS.solo_store_cap(mem) if "MemAvailable" in mem and "MemTotal" in mem else (None, None)   # what a start would compute now
    return {"name": cfg.profile, "launch": cfg.launch_cfg is not None, "args": list(p.get("args") or []), "env": env,
            "sampling": dict(cfg.donor_sampling), "cap": cfg.cap, "win": cfg.win, "wmax": env.get("STRATA_ROUTE_WMAX"),
            "store_gb": store, "cap_mib": cap}


def from_config(seq_cfg: dict, host) -> StepMode:
    cfg = StepConfig(seq_cfg)
    th = ST.load_thresholds(cfg.trigger_thresholds)
    return StepMode(cfg, host, th)
