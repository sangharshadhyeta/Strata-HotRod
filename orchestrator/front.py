#!/usr/bin/env python3
"""The orchestrator's front: listens on the public port, proxies everything to the Qwen server, and runs the hand-off.

Every chat request starts on Qwen (X-Strata-Mode auto, the default).  The trigger (trigger.py) watches Qwen's streamed text;
only when it fires does the front cancel Qwen, evict it (POST /unload?wait=1), start the donor (policy.py decides the store and
the cap from /proc/meminfo), give the donor the last user turn and Qwen's text as its assistant prefix, stop the donor when its
answer ends (or at the step cap), and let Qwen continue from Qwen text + donor text.  A request whose trigger never fires is a
plain Qwen answer and the donor never starts.  X-Strata-Mode: qwen never hands off; donor answers alone (kinds.py).

Two parts of the Qwen server are not used by the front: its engine and its page are unchanged; the page's static files come
from orchestrator/web (a copy of the donor-aware page assets), everything else is proxied.  Provenance of the step flow: the
step mode of branch handoff/page-all (serve/step_mode.py), reimplemented here; nothing is imported from serve/.
"""
from __future__ import annotations

import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import kinds  # noqa: E402
import policy  # noqa: E402
import system  # noqa: E402
import trigger  # noqa: E402

HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host", "te", "upgrade", "proxy-authorization"}
TEXT_FIELDS = ("reasoning_content", "reasoning", "content")
SAMPLE_S = 1.0          # serve/telemetry.py SAMPLE_S (the donor's /metrics poll period)
HISTORY = 60            # serve/telemetry.py HISTORY: the Monitor's traces hold this many seconds


class HandoffFailed(ValueError):
    """A step failed: the client gets an error event; Qwen is reloaded."""


def abs_path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def sse(obj) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


def delta_chunk(model, field: str, text: str) -> dict:
    return {"object": "chat.completion.chunk", "model": model,
            "choices": [{"index": 0, "delta": {field: text}, "finish_reason": None}]}


def finish_chunk(model, reason) -> dict:
    return {"object": "chat.completion.chunk", "model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def last_user_text(messages) -> str:
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                return "".join(p.get("text", "") for p in c if isinstance(p, dict))
            return str(c or "")
    raise HandoffFailed("the request has no user message")


class SSESink:
    """The client's stream: the chunks of the Qwen server's format, one per delta."""

    def __init__(self, h, model):
        self.h, self.model, self.opened, self.broken = h, model, False, False

    def _write(self, b: bytes):
        if self.broken:
            return
        try:
            self.h.wfile.write(b)
            self.h.wfile.flush()
        except OSError:
            self.broken = True

    def start(self):
        if not self.opened:
            self.opened = True
            self.h.send_response(200)
            self.h.send_header("Content-Type", "text/event-stream")
            self.h.send_header("Cache-Control", "no-cache")
            self.h.send_header("Connection", "close")
            self.h.end_headers()

    def delta(self, field, text):
        self.start()
        self._write(sse(delta_chunk(self.model, field, text)))

    def error(self, msg):
        self.start()
        self._write(sse({"error": {"type": "server_error", "message": msg}}))

    def finish(self, reason):
        self.start()
        self._write(sse(finish_chunk(self.model, reason)))
        self._write(b"data: [DONE]\n\n")


class JSONSink:
    """A stream:false request: the same deltas, stitched into one answer of the Qwen server's non-stream shape."""

    def __init__(self, model):
        self.model, self.parts, self.err, self.reason = model, {"content": [], "reasoning_content": []}, None, None

    def start(self):
        pass

    def delta(self, field, text):
        self.parts["reasoning_content" if field.startswith("reasoning") else "content"].append(text)

    def error(self, msg):
        self.err = msg

    def finish(self, reason):
        self.reason = reason

    def respond(self, h):
        if self.err:
            return send_json(h, 500, {"error": {"type": "server_error", "message": self.err}})
        msg = {"role": "assistant", "content": "".join(self.parts["content"])}
        reasoning = "".join(self.parts["reasoning_content"])
        if reasoning:
            msg["reasoning_content"] = reasoning
        send_json(h, 200, {"object": "chat.completion", "created": int(time.time()), "model": self.model,
                           "choices": [{"index": 0, "message": msg, "finish_reason": self.reason or "stop"}]})


def send_json(h, code: int, obj) -> None:
    body = json.dumps(obj, ensure_ascii=False).encode()
    h.send_response(code)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(body)))
    h.send_header("Connection", "close")
    h.end_headers()
    h.wfile.write(body)


def donor_reading(m: dict):
    """(phase, decode tok/s, read tok/s, tokens held, window) from the donor's /metrics (serve/donor_view.py donor_reading)."""
    live = m.get("live") or {}
    hw = m.get("hardware") or {}
    phase = {"reading": "read", "generating": "write"}.get(live.get("state"))
    if phase is None:
        return None, 0.0, 0.0, 0, 0
    if phase == "read":
        decode, read = 0.0, hw.get("prefill_tok_s_now") or live.get("prefill_tok_s_mean") or 0.0
        held = live.get("prompt_read") or 0
    else:
        decode, read = live.get("tok_s") or 0.0, 0.0
        held = (live.get("prompt_tokens") or 0) + (live.get("generated") or 0)
    window = (m.get("engine") or {}).get("max_context") or 0
    return phase, float(decode), float(read), int(held), int(window)


class Front:
    def __init__(self, cfg: dict, emb=None, trigger_factory=None):
        self.cfg = cfg
        with open(abs_path(cfg["footprints"]), encoding="utf-8") as f:
            self.fp = json.load(f)
        self.qwen_url = cfg["qwen"]["url"].rstrip("/")
        self.qwen_model = cfg["qwen"]["host_model"]
        self.key = system.read_json(cfg["qwen"]["info_file"])["api_key"]
        self.donor_model = cfg["donor"]["model"]
        self.donor_url = cfg["donor"]["url"].rstrip("/")
        self.step = cfg["step"]
        self.sampling = dict(cfg["donor_sampling"])
        self.emb = emb or (lambda texts: trigger.embed(texts, self.step["nomic_url"]))
        self.trigger_factory = trigger_factory
        self.th = trigger.load_thresholds(abs_path(self.step["trigger_thresholds"]))
        m, meas = self.fp, self.fp["measured"]
        f = m["timeout_factor"]
        self.unload_timeout_s = f * meas["qwen_unload_s"]
        self.start_wait_s = f * meas["donor_start_s"]
        self.stream_timeout_s = f * (meas["qwen_reload_s"] + meas["donor_start_s"] + self.step["cap"] / meas["donor_min_tok_s"])
        self.meminfo = system.meminfo_mib         # injectable in tests
        self.machine = threading.RLock()          # one hand-off or model change at a time
        self.donor = None                         # {"pid", "unit", "store_gb", "cap_mib"} while the front runs the donor
        self.launch = None
        self.reading = None                       # the donor's live reading (poll thread)
        self.hist_lock = threading.Lock()
        self.hist = {k: deque([0.0] * HISTORY, maxlen=HISTORY) for k in ("donor_tok_s", "donor_read_tok_s")}
        self.spans = deque(maxlen=50)             # the donor's writing spans, the server's clock (time.time())
        self.seq = len(os.listdir(cfg["record_dir"])) if os.path.isdir(cfg["record_dir"]) else 0
        os.makedirs(cfg["record_dir"], exist_ok=True)
        threading.Thread(target=self._poll_loop, name="donor-poll", daemon=True).start()

    # ---- HTTP helpers ---------------------------------------------------------------------------------------------------
    def _auth(self, extra=None):
        h = {"Authorization": "Bearer " + str(self.key), "Content-Type": "application/json", "X-Strata-Page": "1"}
        h.update(extra or {})
        return h

    def _post(self, url, body, timeout, headers=None):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers or self._auth(), method="POST")
        return urllib.request.urlopen(req, timeout=timeout)

    def qwen_loaded(self) -> bool:
        with urllib.request.urlopen(self.qwen_url + "/health", timeout=self.unload_timeout_s) as r:
            return bool(json.load(r).get("loaded"))

    def unload_qwen(self, rec: dict) -> None:
        t = time.monotonic()
        try:
            req = urllib.request.Request(self.qwen_url + "/unload?wait=1", data=b"{}", method="POST", headers=self._auth())
            with urllib.request.urlopen(req, timeout=self.unload_timeout_s) as r:
                reply = r.read(400).decode("utf-8", "replace")
        except (OSError, urllib.error.HTTPError) as e:
            raise HandoffFailed(f"Qwen did not unload: {e}") from None
        rec["unload"] = {"s": round(time.monotonic() - t, 3), "reply": reply}

    # ---- the donor process ------------------------------------------------------------------------------------------------
    def donor_up(self) -> bool:
        return self.donor is not None and any(system.alive(p) for p in system.tree(self.donor["pid"]))

    def start_donor(self, store_gb: int, cap_mib: int, rec: dict) -> None:
        L = self.cfg["donor"]["launch"]
        e = L["env"]
        info_path = self.cfg["donor"]["info_file"]
        if os.path.exists(info_path):
            os.remove(info_path)
        env = dict(os.environ)
        env.update({k: v for k, v in e.items() if k != "EXTRA_ENV"})
        env["EXTRA_ENV"] = f"DS4_STORE_GB={store_gb}," + e["EXTRA_ENV"]
        env["MEM_CAP_MIB"] = str(cap_mib)
        t = time.monotonic()
        with open(L["log"], "ab") as log:
            self.launch = subprocess.Popen([L["python"], L["launcher"]], env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
        while not os.path.exists(info_path):
            if self.launch.poll() not in (None, 0):
                raise HandoffFailed(f"the donor launcher failed (exit {self.launch.returncode}), see {L['log']}")
            if time.monotonic() - t > self.start_wait_s:
                raise HandoffFailed("the donor launcher wrote no info file")
            time.sleep(0.2)
        info = system.read_json(info_path)
        self.donor = {"pid": info["pid"], "unit": info["unit"], "store_gb": store_gb, "cap_mib": cap_mib}
        while True:
            if self._donor_healthy():
                break
            if not self.donor_up() or time.monotonic() - t > self.start_wait_s:
                self.stop_donor(rec)
                raise HandoffFailed("the donor did not answer its health check")
            time.sleep(0.5)
        rec["start"] = {"s": round(time.monotonic() - t, 3), "store_gb": store_gb, "cap_mib": cap_mib}

    def _donor_healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.donor_url + "/health", timeout=5) as r:
                return str(json.load(r).get("model", "")).lower() == self.cfg["donor"]["health_model"]
        except (OSError, ValueError):
            return False

    def stop_donor(self, rec: dict | None = None) -> None:
        if self.donor is None:
            return
        t = time.monotonic()
        ok = system.stop_tree(self.donor["pid"], self.donor["unit"], self.start_wait_s)
        self.donor = None
        if self.spans and self.spans[-1]["end"] is None:
            self.spans[-1]["end"] = time.time()
        if rec is not None:
            rec["donor_stop"] = {"s": round(time.monotonic() - t, 3), "stopped": ok}

    def settle(self, want: str, rec: dict) -> None:
        """Runs the policy until it says nothing: each action is followed by a fresh decision."""
        for _ in range(6):
            mem = self.meminfo()
            d = policy.decide(want, self.qwen_loaded(), self.donor_up(),
                              self.donor["store_gb"] if self.donor else None,
                              mem["MemAvailable"], mem["MemTotal"], self.fp)
            rec.setdefault("decisions", []).append({**d, "mem_avail_mib": mem["MemAvailable"], "gpu_mib": system.gpu_used_mib()})
            a = d["action"]
            if a == "nothing":
                return
            if a == "evict_qwen":
                self.unload_qwen(rec)
            elif a == "evict_donor":
                self.stop_donor(rec)
            elif a == "start_donor":
                self.start_donor(d["store_gb"], d["cap_mib"], rec)
            else:
                raise HandoffFailed(d["reason"])
        raise HandoffFailed("the eviction policy did not settle")

    def reload_qwen(self, rec: dict) -> None:
        t = time.monotonic()
        try:
            body = {"model": self.qwen_model, "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1, "stream": False}
            with self._post(self.qwen_url + "/v1/chat/completions", body, self.stream_timeout_s) as r:
                r.read()
            rec["qwen_reload_after_failure_s"] = round(time.monotonic() - t, 3)
        except (OSError, urllib.error.HTTPError) as e:
            rec["qwen_reload_after_failure_s"] = f"failed: {e}"

    # ---- the three parts -------------------------------------------------------------------------------------------------
    def _qwen_request(self, body: dict, prefix, headers_ok=True):
        b = dict(body)
        b["model"] = self.qwen_model
        b["stream"] = True
        b.setdefault("max_tokens", self.step["host_max_tokens"])
        b.setdefault("strata_memory", False)
        b.setdefault("strata_mcp", False)
        b.pop("strata_assistant_prefix", None)
        if prefix:
            b["strata_assistant_prefix"] = prefix
        return urllib.request.Request(self.qwen_url + "/v1/chat/completions", data=json.dumps(b).encode(),
                                      headers=self._auth(), method="POST")

    def qwen_stream(self, body: dict, prefix, sink, rec: dict, trig=None):
        """Streams Qwen's answer into the sink. With trig: stops at the trigger. Returns (texts, finish, fired, first_s)."""
        req = self._qwen_request(body, prefix)
        t0 = time.perf_counter()
        try:
            resp = urllib.request.urlopen(req, timeout=self.stream_timeout_s)
        except urllib.error.HTTPError as e:
            raise HandoffFailed(f"Qwen refused the request: HTTP {e.code} {e.read(300).decode('utf-8', 'replace')}") from None
        except OSError as e:
            raise HandoffFailed(f"Qwen did not answer ({type(e).__name__}: {e})") from None
        texts, finish, fired, first = [], None, None, None
        with resp:                                   # leaving the block closes the stream: Qwen's decode is cancelled
            for line in resp:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    ch = (json.loads(payload).get("choices") or [{}])[0]
                except ValueError:
                    continue
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta") or {}
                field = next((f for f in TEXT_FIELDS if d.get(f)), None)
                if not field:
                    continue
                t = time.perf_counter() - t0
                if first is None:
                    first = round(t, 4)
                texts.append((field, d[field]))
                sink.delta(field, d[field])
                if trig is not None and trig.ok:
                    try:
                        if trig.add(t, d[field]):
                            fired = trig.fired
                            break
                    except trigger.EmbedError as e:
                        trig.ok = False
                        rec.setdefault("trigger_errors", []).append(str(e))
        return texts, finish, fired, first

    def donor_stream(self, messages, prefix, sink, rec: dict, max_tokens: int):
        """The donor's answer to messages (its own default sampling). Returns (text, finish)."""
        b = {"model": self.donor_model, "messages": messages, "max_tokens": max_tokens, "stream": True}
        if prefix is not None:
            b["strata_assistant_prefix"] = prefix
        for k, v in self.sampling.items():
            b.setdefault(k, v)
        req = urllib.request.Request(self.donor_url + "/v1/chat/completions", data=json.dumps(b).encode(),
                                     headers=self._auth({"X-Strata-Page": "0"}), method="POST")
        t0 = time.perf_counter()
        try:
            resp = urllib.request.urlopen(req, timeout=self.stream_timeout_s)
        except urllib.error.HTTPError as e:
            raise HandoffFailed(f"the donor refused the request: HTTP {e.code} {e.read(300).decode('utf-8', 'replace')}") from None
        except OSError as e:
            raise HandoffFailed(f"the donor did not answer ({type(e).__name__}: {e})") from None
        out, finish, seen_done, first = [], None, False, None
        span = {"start": time.time(), "end": None, "phase": "read", "model": self.donor_model}
        self.spans.append(span)
        with resp:
            for line in resp:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    seen_done = True
                    break
                try:
                    ch = (json.loads(payload).get("choices") or [{}])[0]
                except ValueError:
                    continue
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta") or {}
                field = next((f for f in TEXT_FIELDS if d.get(f)), None)
                if field:
                    if first is None:
                        first = round(time.perf_counter() - t0, 4)
                        span["phase"] = "write"
                    out.append(d[field])
                    sink.delta(field, d[field])
        span["end"] = time.time()
        rec["donor"] = {"first_event_s": first, "chars": sum(len(x) for x in out), "finish": finish, "prefix_chars": len(prefix or "")}
        if not seen_done:
            raise HandoffFailed("the donor ended its answer before [DONE]")
        return "".join(out), finish

    # ---- the request flows -------------------------------------------------------------------------------------------------
    def auto(self, body: dict, stream: bool, sink, rec: dict) -> None:
        """Qwen answers; the trigger may hand off to the donor; Qwen continues from the donor's text."""
        self.settle("qwen", rec)
        trig = None
        if self.trigger_factory is not None:
            trig = self.trigger_factory()
        else:
            trig = trigger.Trigger(self.th, emb=self.emb)
        trig.ok = True
        t0 = time.perf_counter()
        texts, finish, fired, first = self.qwen_stream(body, None, sink, rec, trig)
        qwen_text = "".join(t for _, t in texts)
        rec["qwen_part"] = {"chars": len(qwen_text), "first_event_s": first, "total_s": round(time.perf_counter() - t0, 3),
                            "finish": finish, "tokens_events": len(texts)}
        rec["trigger"] = {"fired": fired, "errors": rec.get("trigger_errors")}
        if fired is None:
            rec["outcome"] = "qwen_only"
            sink.finish(finish or "stop")
            return
        rec["outcome"] = "handoff"
        rec["trigger"]["rows"] = [r for r in trig.rows[max(0, fired - 3):fired + 1]]
        self.settle("auto", rec)                     # Qwen goes out (its stream is closed), then the donor starts with the computed store and cap
        donor_text, dfin = self.donor_stream(
            [{"role": "user", "content": last_user_text(body.get("messages"))}], qwen_text, sink, rec, self.step["cap"])
        rec["donor_part"] = {"chars": len(donor_text), "finish": dfin}
        self.stop_donor(rec)
        t = time.perf_counter()
        cont_texts, cfin, _, cfirst = self.qwen_stream(body, qwen_text + donor_text, sink, rec)
        rec["handback"] = {"first_event_s": cfirst, "chars": sum(len(x) for _, x in cont_texts), "finish": cfin,
                           "total_s": round(time.perf_counter() - t, 3)}
        rec["texts"] = {"qwen_part": qwen_text, "donor_part": donor_text,
                        "qwen_continue": "".join(x for _, x in cont_texts)}
        sink.finish(cfin or "stop")

    def donor_only(self, body: dict, stream: bool, sink, rec: dict) -> None:
        self.settle("donor", rec)
        messages = body.get("messages") or []
        mx = body.get("max_tokens") or self.step["host_max_tokens"]
        text, fin = self.donor_stream(messages, None, sink, rec, mx)
        rec["texts"] = {"donor_part": text}
        sink.finish(fin or "stop")

    def run(self, h, body: dict, mode: str, stream: bool) -> None:
        model = str(body.get("model") or self.qwen_model)
        sink = SSESink(h, model) if stream else JSONSink(model)
        rec = {"seq": None, "started": time.time(), "mode": mode, "stream": stream, "outcome": None, "error": None,
               "texts": None}
        t0 = time.monotonic()
        with self.machine:
            self.seq += 1
            rec["seq"] = self.seq
            try:
                if "strata_assistant_prefix" in body:
                    raise HandoffFailed('"strata_assistant_prefix" is refused on a step request (the front builds it)')
                if mode == "donor":
                    self.donor_only(body, stream, sink, rec)
                else:
                    self.auto(body, stream, sink, rec)
            except HandoffFailed as e:
                rec["error"] = str(e)
                sink.error(str(e))
                self.stop_donor(rec)
                self.reload_qwen(rec)
                sink.finish("error")
            except Exception as e:                   # a bug: the same clean failure, the machine goes back to Qwen
                rec["error"] = f"{type(e).__name__}: {e}"
                sink.error(rec["error"])
                try:
                    self.stop_donor(rec)
                except Exception as e2:
                    rec["error"] += f"; donor stop failed: {e2}"
                sink.finish("error")
            finally:
                rec["total_s"] = round(time.monotonic() - t0, 3)
                self.write_record(rec)
        if isinstance(sink, JSONSink):
            sink.respond(h)

    def write_record(self, rec: dict) -> None:
        try:
            with open(os.path.join(self.cfg["record_dir"], f"step_{rec['seq']:03d}.json"), "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1)
        except OSError as e:
            print(f"[orchestrator] record not written: {e}", flush=True)

    # ---- metrics and health -------------------------------------------------------------------------------------------------
    def _poll_loop(self):
        while True:
            time.sleep(SAMPLE_S)
            self.sample_donor()

    def sample_donor(self):
        """One sample per SAMPLE_S: the donor's speeds (0.0 when it is idle, down or does not answer), kept for the Monitor."""
        try:
            self.reading = self._read_donor()
        except Exception:
            self.reading = None
        rd = self.reading or {}
        with self.hist_lock:
            self.hist["donor_tok_s"].append(round(float(rd.get("decode") or 0.0), 2))
            self.hist["donor_read_tok_s"].append(round(float(rd.get("read") or 0.0), 2))

    def _read_donor(self):
        if not self.donor_up():
            return None
        req = urllib.request.Request(self.donor_url + "/metrics", headers={"Authorization": "Bearer " + str(self.key)})
        with urllib.request.urlopen(req, timeout=SAMPLE_S * 5) as r:
            m = json.load(r)
        phase, decode, read, held, window = donor_reading(m)
        return {"phase": phase, "decode": decode, "read": read, "held": held, "window": window}

    def donor_block(self) -> dict:
        rd = self.reading or {}
        open_span = next((s for s in reversed(self.spans) if s["end"] is None), None)
        up = self.donor_up()
        return {"model": self.donor_model, "up": up, "active": open_span is not None and up,
                "phase": open_span["phase"] if open_span else None,
                "donor_spans": [dict(s) for s in list(self.spans)[-20:]], "now": time.time(),
                "ctx": {"tokens": rd.get("held", 0), "max": rd.get("window", 0)}, "standin_only": False,
                "store_gb": self.donor["store_gb"] if self.donor else None}

    def metrics(self, h) -> None:
        try:
            req = urllib.request.Request(self.qwen_url + "/metrics", headers={"Authorization": "Bearer " + str(self.key)})
            with urllib.request.urlopen(req, timeout=10) as r:
                m = json.load(r)
        except (OSError, ValueError) as e:
            return send_json(h, 502, {"error": {"type": "server_error", "message": f"Qwen /metrics: {e}"}})
        eng = m.setdefault("engine", {})
        eng["donor"] = self.donor_block()
        with self.hist_lock:
            m.setdefault("history", {}).update({k: list(v) for k, v in self.hist.items()})
        hw = m.setdefault("hardware", {})
        rd = self.reading or {}
        hw["donor_tok_s"] = rd.get("decode", 0.0)
        hw["donor_read_tok_s"] = rd.get("read", 0.0)
        send_json(h, 200, m)


def make_handler(front: Front):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "strata-orchestrator"

        def log_message(self, fmt, *args):
            print(f"[orchestrator] {self.address_string()} {fmt % args}", flush=True)

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        def _static(self, rel: str) -> bool:
            base = abs_path(front.cfg["web_dir"])
            full = os.path.normpath(os.path.join(base, rel))
            if not full.startswith(base + os.sep) or not os.path.isfile(full):
                return False
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            with open(full, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return True

        def _proxy(self, method: str, body: bytes | None):
            hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            req = urllib.request.Request(front.qwen_url + self.path, data=body, headers=hdrs, method=method)
            try:
                resp = urllib.request.urlopen(req, timeout=front.stream_timeout_s)
            except urllib.error.HTTPError as e:
                resp = e
            except OSError as e:
                return send_json(self, 502, {"error": {"type": "server_error", "message": f"Qwen: {e}"}})
            self.send_response(resp.status if hasattr(resp, "status") else resp.code)
            for k, v in resp.headers.items():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                while True:
                    chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except OSError:
                pass

        def _dispatch(self, method: str):
            path = self.path.split("?", 1)[0]
            if method == "GET" and path in ("/", "/web", "/web/"):
                return self._static("index.html") or self._proxy(method, None)
            if method == "GET" and path.startswith("/web/") and self._static(path[len("/web/"):]):
                return
            if method == "GET" and path == "/metrics":
                return front.metrics(self)
            body = self._body() if method in ("POST", "PUT", "PATCH", "DELETE") else None
            if method == "POST" and path == "/v1/chat/completions":
                try:
                    obj = json.loads(body or b"{}")
                except ValueError:
                    return send_json(self, 400, {"error": {"type": "invalid_request", "message": "the body is not JSON"}})
                if not isinstance(obj, dict):
                    return send_json(self, 400, {"error": {"type": "invalid_request", "message": "the body is not an object"}})
                try:
                    mode = kinds.kind(self.headers)
                except kinds.KindError as e:
                    return send_json(self, 400, {"error": {"type": "invalid_request", "message": str(e)}})
                if mode == "qwen":
                    with front.machine:
                        front.settle("qwen", {})
                        return self._proxy(method, body)
                return front.run(self, obj, mode, bool(obj.get("stream")))
            if method == "GET" and path == "/health":
                return self._health()
            return self._proxy(method, body)

        def _health(self):
            req = urllib.request.Request(front.qwen_url + "/health")
            try:
                with urllib.request.urlopen(req, timeout=10) as r:
                    j = json.load(r)
            except (OSError, ValueError) as e:
                return send_json(self, 502, {"error": {"type": "server_error", "message": f"Qwen /health: {e}"}})
            j["donor_model"] = front.donor_model
            send_json(self, 200, j)

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def do_PUT(self):
            self._dispatch("PUT")

        def do_DELETE(self):
            self._dispatch("DELETE")

        def do_PATCH(self):
            self._dispatch("PATCH")

    return Handler


def serve(cfg: dict, emb=None, trigger_factory=None, host=None, port=None) -> ThreadingHTTPServer:
    front = Front(cfg, emb=emb, trigger_factory=trigger_factory)
    srv = ThreadingHTTPServer((host or cfg["front"]["host"], port if port is not None else cfg["front"]["port"]), make_handler(front))
    srv.daemon_threads = True
    srv.front = front
    return srv


def main(argv) -> int:
    cfg_path = argv[argv.index("--config") + 1] if "--config" in argv else os.path.join(HERE, "config.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    srv = serve(cfg)
    print(f"[orchestrator] front on {cfg['front']['host']}:{cfg['front']['port']}, Qwen {cfg['qwen']['url']}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
