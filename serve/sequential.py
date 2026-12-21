"""Sequential donor mode (config "sequential"; off unless configured).  The card runs ONE model at a time, in two processes:
the host (this server's engine, Qwen) and the donor (its own server on config "donor_url", e.g. DeepSeek).  A request that
names the donor model moves the card to the donor; the host's next request moves it back.

Hand-off (a donor request), in order:
  1. STOP the host's running request (if one runs), SAVE the host's session (engine SAVE, through the FIFO).
  2. PARK the host (engine PARK: its expert cache, dense weights and drafter leave the card), then RAM give-back.
  3. A session within the donor's native tail (cfg.tail, the relay's tail): nothing more, the donor reads the whole chat itself.
     A longer session: donor head read (one system turn with empty content: the template's start only) + SAVEKEPT -> head file.
  4. Longer session: the host session's own text (handoff_map_cli --print-text) is encoded by the donor; the map (subprocess:
     handoff_map_cli.py, device from config) maps those ids -> hybrid file; donor ADOPT; the hybrid's remaining session ids
     (the native tail) and the new question's ids are APPENDed, so the donor reads them natively.  No caller-chosen text is mapped:
     a request carrying "strata_assistant_prefix" is refused.
  5. Donor VRAM: its expert arena grows to the reserve asked (its own floor stops it).
  6. The donor's own answer is streamed to the client.
Hand-back (the host's next request): donor VRAM shrinks to the whole card (its floor), host UNPARK (verify must be ok),
RESTORE of the saved session when the prompt starts with the saved ids, RAM release.

A failure at any step: best-effort host UNPARK and RAM release, donor pins off, HandoffFailed (the server answers 502 with the
reason).  Nothing here starts or stops an engine process.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from serve.donor_view import DonorView

DEFAULT_MAP_TIMEOUT_S = 600.0      # the converter (handoff_duo.hpp kHandoffMapTimeoutS): killed on expiry
DEFAULT_DONOR_TIMEOUT_S = 900.0    # one donor request (its head read and its answer)
DEFAULT_TAIL = 256                 # tokens the donor reads natively after the hybrid (relay_live.py's tail)
# The donor's sampling for a request that names none: the model card's local-deployment recommendation (temperature 1.0, top_p 0.95
# for the 0731 release, huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) plus the DS4 project's min_p 0.05 (raw.githubusercontent.com/
# antirez/ds4 MODEL_CARD.md).  The relay's 0.6 looped ("The city is a municipality in Portugal." repeated) on this one-bit-quantised pack.
DEFAULT_DONOR_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "min_p": 0.05}
MAP_DEVICES = ("auto", "cpu", "cuda", "none")
OS_HEADROOM_FRACTION = 0.08        # RAM kept free for the OS while the map runs (the share safe_build.sh keeps back too)


class HandoffFailed(ValueError):
    """A hand-off or hand-back failed: the request did not run on the model it named.  A ValueError, so a stream that already
    started ends with the error; before the answer starts the server answers 502 with this reason."""


def _log(msg: str) -> None:
    print(f"[strata] sequential: {msg}", flush=True)


def card_total_mib() -> int | None:
    """The GPU's total memory in MiB (nvidia-smi), None when unreadable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return int(out[0]) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def ram_total_mib() -> int | None:
    """The machine's RAM in MiB (/proc/meminfo), None when unreadable."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


class Config:
    """The config's "sequential" object, checked.  Sizes come from the card and the machine unless the config names them."""

    def __init__(self, cfg: dict):
        if not isinstance(cfg, dict):
            raise ValueError('"sequential" must be an object')

        def text(key: str) -> str:
            v = cfg.get(key)
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f'"sequential".{key} must be a non-empty string')
            return v.strip()

        def absolute(key: str) -> str:
            v = text(key)
            if not os.path.isabs(v):
                raise ValueError(f'"sequential".{key} must be an absolute path')
            return v

        def number(key: str, default: float) -> float:
            v = cfg.get(key, default)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                raise ValueError(f'"sequential".{key} must be a number above 0')
            return float(v)

        self.model = text("model")                                  # the request's "model" that names the donor
        self.donor_url = text("donor_url").rstrip("/")
        if not self.donor_url.startswith(("http://", "https://")):
            raise ValueError('"sequential".donor_url must start with http:// or https://')
        self.donor_key = cfg.get("donor_key") or None
        self.donor_slot_dir = absolute("donor_slot_dir")           # the donor's slot_save_path (its SAVEKEPT / ADOPT files)
        self.host_slot_dir = absolute("host_slot_dir")             # the host's session files (SAVE / RESTORE paths)
        self.map_cmd = absolute("map_cmd")                         # serve/handoff_map_cli.py of the hand-off map
        self.map_python = cfg.get("map_python") or sys.executable
        self.map_device = cfg.get("map_device", "auto")
        if self.map_device not in MAP_DEVICES:
            raise ValueError('"sequential".map_device must be one of ' + ", ".join(MAP_DEVICES))
        wrapper = cfg.get("map_wrapper")                           # null: the computed memory cap (map_wrapper_for); a list overrides it
        if wrapper is not None and (not isinstance(wrapper, list) or not all(isinstance(x, str) for x in wrapper)):
            raise ValueError('"sequential".map_wrapper must be null or a list of strings')
        self.map_wrapper = None if wrapper is None else list(wrapper)
        mem = cfg.get("map_mem_mib")                               # null: the cap is computed from the machine's free RAM
        if mem is not None and (isinstance(mem, bool) or not isinstance(mem, int) or mem <= 0):
            raise ValueError('"sequential".map_mem_mib must be null or a whole number of MiB above 0')
        self.map_mem_mib = mem
        self.map_timeout_s = number("map_timeout_s", DEFAULT_MAP_TIMEOUT_S)
        self.donor_timeout_s = number("donor_timeout_s", DEFAULT_DONOR_TIMEOUT_S)
        self.tail = int(number("tail", DEFAULT_TAIL))
        sampling = dict(DEFAULT_DONOR_SAMPLING)
        if cfg.get("donor_temperature") is not None:               # the old single-field spelling still works
            sampling["temperature"] = number("donor_temperature", sampling["temperature"])
        block = cfg.get("donor_sampling") or {}
        if not isinstance(block, dict):
            raise ValueError('"sequential".donor_sampling must be an object (temperature, top_p, min_p, ...)')
        sampling.update({k: v for k, v in block.items() if v is not None})
        self.donor_sampling = sampling
        self.donor_temperature = sampling["temperature"]
        reserve = cfg.get("donor_reserve_mib", 0)                  # 0: the donor grows to its own floor (nothing kept free for others)
        if reserve is not None and (isinstance(reserve, bool) or not isinstance(reserve, int) or reserve < 0):
            raise ValueError('"sequential".donor_reserve_mib must be a whole number of MiB (0 or more) or null')
        self.donor_reserve_mib = reserve
        self.card_mib = cfg.get("card_mib") or card_total_mib()    # hand-back: the donor gives the whole card back
        ram = cfg.get("ram_mib")                                   # opt-in: the host's RAM give-back (RAM <mib>); null = no RAM step
        if ram is not None and (isinstance(ram, bool) or not isinstance(ram, int) or ram <= 0):
            raise ValueError('"sequential".ram_mib must be null or a whole number of MiB above 0')
        self.ram_mib = ram


def from_config(cfg: dict, host) -> "Sequential":
    return Sequential(Config(cfg), host)


def head_token_count(meta_path: str) -> int:
    """The token count of a slot's .meta (the layout handoff_map.read_meta_tokens reads: magic, ident, then the token list)."""
    with open(meta_path, "rb") as f:
        head = f.read(16)
        if len(head) < 16:
            raise ValueError(f"{meta_path} is too short to be a slot meta")
        il = struct.unpack("<Q", head[8:16])[0]
        f.seek(16 + il + 8)
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError(f"{meta_path} has no token count")
        return struct.unpack("<Q", raw)[0]


def prefix_of(saved: list, prompt: list) -> bool:
    """True when the prompt starts with the saved session's ids (the RESTORE rule)."""
    return len(saved) <= len(prompt) and list(prompt[:len(saved)]) == list(saved)


def donor_body(cfg: "Config", req: dict) -> dict:
    """The donor's answer request: the client's request, with the donor's normal sampling where the client sent none (greedy
    decoding loops on this model: an answer of 'city that is a city ...' at temperature 0)."""
    b = dict(req)
    for key, value in cfg.donor_sampling.items():              # a field the client sent (even 0) wins; a missing or null one gets the donor's value
        if b.get(key) is None:
            b[key] = value
    return b


def head_body(req: dict) -> dict:
    """The donor's head read: the template's start only (the history is mapped and the question is APPENDed), one token, prefill
    only (the engine keeps the read).  The donor refuses an empty messages list (serve/frontend.py require_messages: "messages must
    be a non-empty list"), so the head is one system turn with empty content: the DeepSeek template renders it as the BOS and the
    system (reasoning effort) line and nothing else, i.e. the template's start."""
    b = dict(req)
    b["messages"] = [{"role": "system", "content": ""}]
    b["max_tokens"] = 1
    b["stream"] = False
    b["strata_prefill"] = True
    return b


def meminfo_mib() -> dict:
    """MemTotal and MemAvailable of this machine in MiB (empty when /proc/meminfo cannot be read)."""
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    out[key] = int(rest.split()[0]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return out


def map_cap_mib(cfg: Config) -> int:
    """The converter's memory cap in MiB: the config's map_mem_mib, else what is free now (the host gave its RAM back just before
    the map) less the OS headroom.  The map's inputs are the host session file and the donor head; its work is bounded by RAM."""
    if cfg.map_mem_mib is not None:
        return cfg.map_mem_mib
    m = meminfo_mib()
    if "MemAvailable" not in m or "MemTotal" not in m:
        raise HandoffFailed("the machine's free RAM is unknown: set sequential.map_mem_mib")
    return int(m["MemAvailable"] - m["MemTotal"] * OS_HEADROOM_FRACTION)


def map_wrapper_for(cfg: Config) -> list:
    """The command prefix that runs the converter: the config's map_wrapper, else a systemd scope with MemoryMax = map_cap_mib
    (no swap), so an overgrown converter is stopped by its own cap instead of taking the host down."""
    if cfg.map_wrapper is not None:
        return list(cfg.map_wrapper)
    cap = map_cap_mib(cfg)
    if cap <= 0:
        raise HandoffFailed(f"no RAM left for the map ({cap} MiB free after the OS headroom)")
    return ["systemd-run", "--scope", "-q", "-p", f"MemoryMax={cap}M", "-p", "MemorySwapMax=0"]


def map_argv(cfg: Config, wrapper: list, qwen_slot: str, head: str, head_len: int, ids_file: str, out: str) -> list:
    return list(wrapper) + [cfg.map_python, cfg.map_cmd, "--qwen-slot", qwen_slot, "--ds-head", head,
                            "--head-len", str(head_len), "--session-ids", ids_file, "--out", out,
                            "--device", cfg.map_device, "--tail", str(cfg.tail)]


def ids_argv(cfg: Config, wrapper: list, qwen_slot: str, ids_out: str) -> list:
    return list(wrapper) + [cfg.map_python, cfg.map_cmd, "--print-ids", "--qwen-slot", qwen_slot, "--ids-out", ids_out]


def text_argv(cfg: Config, wrapper: list, qwen_slot: str, text_out: str) -> list:
    return list(wrapper) + [cfg.map_python, cfg.map_cmd, "--print-text", "--qwen-slot", qwen_slot, "--text-out", text_out]


def last_user_text(req: dict) -> str:
    """The text of the request's last user turn: the question the donor reads natively after the hybrid."""
    for m in reversed(req.get("messages") or []):
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts = [p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"]
            return "\n".join(parts)
        break
    raise HandoffFailed("the donor request has no user turn to answer")


def donor_post(cfg: Config, path: str, body: dict) -> dict:
    """POST JSON to the donor's server.  HTTP errors and unreadable answers are HandoffFailed with the donor's reason."""
    headers = {"Content-Type": "application/json"}
    if cfg.donor_key:
        headers["Authorization"] = "Bearer " + str(cfg.donor_key)
    req = urllib.request.Request(cfg.donor_url + path, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=cfg.donor_timeout_s) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        raise HandoffFailed(f"the donor refused {path}: HTTP {e.code} {e.read(400).decode('utf-8', 'replace')}") from None
    except (OSError, ValueError) as e:
        raise HandoffFailed(f"the donor did not answer {path} ({type(e).__name__}: {e})") from None


class Sequential:
    """The donor mode for one server.  `host` is the host side (see ServiceHost): busy(), stop(), save(path), restore(path),
    park(unpark), ram(mib, release), prompt_ids(req), monitor(dict)."""

    def __init__(self, cfg: Config, host):
        self.cfg, self.host = cfg, host
        self.held = None                  # the host is parked, the donor holds the card: {"qs", "parked", "head", "hyb"}
        self.writing = False              # a donor answer is being streamed
        self.cond = threading.Condition()
        self.seq = 0
        self.view = DonorView(cfg.donor_url, cfg.donor_key, host.monitor)   # the donor's speeds and context on the Monitor

    def is_donor(self, req: dict) -> bool:
        return req.get("model") == self.cfg.model

    # ---- host side ------------------------------------------------------------------------------------------------------
    def before_host_request(self, req: dict) -> None:
        """Called before a host request: waits for a donor answer in progress, then hands the card back if the donor holds it."""
        with self.cond:
            if not self.cond.wait_for(lambda: not self.writing, timeout=self.cfg.donor_timeout_s):
                raise HandoffFailed("the donor is still writing; try again when it has finished")
            if self.held is None:
                return
            self._hand_back(req)

    def _hand_back(self, req: dict) -> None:
        st, parked = self.held, True          # the host is parked while the donor holds the card: a failure UNPARKs it
        try:
            self._donor_call("/v1/vram", {"reserve_mib": self.cfg.card_mib}, "the donor's VRAM shrink")
            r = self.host.park(True)
            parked = False
            if r.get("verify") != "ok":
                raise HandoffFailed(f"UNPARK verify {r.get('verify')}: the host's weights did not come back exactly")
            _log(f"hand-back: host UNPARK restored {r.get('restored_mib')} MiB in {r.get('ms')} ms")
            saved = self._saved_ids(st["qs"])
            prompt = self.host.prompt_ids(req) if saved is not None else None
            if saved is not None and prompt is not None and prefix_of(saved, prompt):
                self.host.restore(st["qs"])
                _log(f"hand-back: RESTORE of the saved session ({len(saved)} tokens; the prompt starts with it)")
            else:
                _log("hand-back: plain read (the prompt does not start with the saved session)")
            if self.cfg.ram_mib is not None:
                self.host.ram(None, release=True)
            self.held = None
        except Exception as e:
            self._abort_host(parked)
            self.held = None
            raise HandoffFailed(f"hand-back failed: {e}") from None

    def _saved_ids(self, qs: str):
        """The host session's token ids (the converter's --print-ids), None when they cannot be read (a plain read follows)."""
        ids_file = qs[:-4] + ".ids"
        try:
            subprocess.run(ids_argv(self.cfg, map_wrapper_for(self.cfg), qs, ids_file), capture_output=True,
                           timeout=self.cfg.map_timeout_s, check=True)
            with open(ids_file, encoding="ascii") as f:
                return [int(x) for x in f.read().replace("\n", "").split(",") if x != ""]
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            _log(f"the saved session's ids could not be read ({type(e).__name__}); a plain read follows")
            return None

    def _abort_host(self, parked: bool) -> None:
        """Best effort after a failure: the host keeps serving (UNPARK if it is parked), RAM back, pins off."""
        if parked:
            try:
                self.host.park(True)
            except Exception as e:
                _log(f"UNPARK after the failure was refused: {e}")
        if self.cfg.ram_mib is not None:
            try:
                self.host.ram(None, release=True)
            except Exception as e:
                _log(f"RAM release after the failure was refused: {e}")
        self._pins_off()

    def _pins_off(self) -> None:
        self.view.stop()
        try:
            self.host.monitor({"active": False})
        except Exception as e:
            _log(f"donor pins not cleared: {e}")

    # ---- donor side -----------------------------------------------------------------------------------------------------
    def _donor_call(self, path: str, body: dict, what: str) -> dict:
        r = donor_post(self.cfg, path, body)
        if r.get("status", "ok") != "ok":
            raise HandoffFailed(f"{what} failed: {r.get('error') or r}")
        return r

    def _hand_off(self, req: dict) -> None:
        self.seq += 1
        tag = f"{os.getpid()}_{self.seq}"
        qs = os.path.join(self.cfg.host_slot_dir, f"qs_{tag}.bin")
        parked = False
        try:
            if self.host.busy():
                self.host.stop()
                _log("STOP: the host's running request is stopped for the donor")
            saved = self.host.save(qs)
            n_saved = saved.get("tokens") if isinstance(saved, dict) else None
            if not isinstance(n_saved, int) or isinstance(n_saved, bool):
                raise HandoffFailed("the host's SAVE gave no token count")
            _log(f"host session saved: {qs} ({n_saved} tokens)")
            self.held = {"qs": qs}
            if self.cfg.ram_mib is not None:                   # before PARK: the engine refuses every line but PARK/UNPARK/QUIT while parked
                self.host.ram(self.cfg.ram_mib, release=False)
            self.host.park(False)
            parked = True
            _log("host PARK done")
            self.host.monitor({"active": True, "phase": "read"})
            self.view.start()
            if n_saved <= self.cfg.tail:                       # within the donor's native tail: no map, no ADOPT
                _log(f"the session ({n_saved} tokens) is within the native tail ({self.cfg.tail}): the donor reads the chat natively")
            else:
                self._head_map_adopt(req, tag)
            self._donor_call("/v1/vram", {"reserve_mib": self.cfg.donor_reserve_mib}, "the donor's VRAM grow")
            if self.held.get("rest") is not None:              # the native tail and the question, read after ADOPT
                q_ids = self._donor_call("/v1/strata/encode", {"text": last_user_text(req)}, "the donor's encode of the question")
                ids = self.held["rest"] + [int(x) for x in q_ids.get("ids") or []]
                self._donor_call("/v1/strata/append", {"ids": ids}, "the donor's APPEND of the tail and the question")
                _log(f"donor APPEND: {len(ids)} ids (the native tail and the question)")
            _log("donor holds the card")
        except HandoffFailed:
            self._abort_hand_off(parked)
            raise
        except Exception as e:
            self._abort_hand_off(parked)
            raise HandoffFailed(f"hand-off failed: {type(e).__name__}: {e}") from None

    def _head_map_adopt(self, req: dict, tag: str) -> None:
        """The donor's head read and SAVEKEPT; the map of the host session's own text beyond the native tail, ADOPT of the hybrid.
        The remaining session ids and the question's ids are APPENDed after the donor's VRAM grow (serve_donor's order)."""
        head_name = f"head_{tag}.bin"
        self.held["head"] = os.path.join(self.cfg.donor_slot_dir, head_name)
        self._donor_call("/v1/chat/completions", head_body(req), "the donor's head read")
        self._donor_call("/v1/strata/save_kept", {"file": head_name}, "the donor's SAVEKEPT")
        self._map_and_adopt(tag)

    def _session_ids(self, tag: str) -> list:
        """The host session's own text (handoff_map_cli --print-text) encoded by the donor: the ids the map converts."""
        text_file = os.path.join(self.cfg.host_slot_dir, f"text_{tag}.txt")
        wrapper = map_wrapper_for(self.cfg)
        try:
            subprocess.run(text_argv(self.cfg, wrapper, self.held["qs"], text_file), capture_output=True,
                           timeout=self.cfg.map_timeout_s, check=True)
            with open(text_file, encoding="utf-8") as f:
                text = f.read()
        except (OSError, subprocess.SubprocessError) as e:
            raise HandoffFailed(f"the host session's text could not be read ({type(e).__name__})") from None
        if not text:
            raise HandoffFailed("the host session has no text to map")
        ids = self._donor_call("/v1/strata/encode", {"text": text}, "the donor's encode of the session").get("ids")
        if not isinstance(ids, list) or not ids:
            raise HandoffFailed("the donor's encode gave no ids")
        return [int(x) for x in ids]

    def _map_and_adopt(self, tag: str) -> None:
        ses = self._session_ids(tag)
        ids_file = os.path.join(self.cfg.donor_slot_dir, f"ses_{tag}.ids")
        with open(ids_file, "w", encoding="ascii") as f:
            f.write(",".join(str(x) for x in ses) + "\n")
        hyb_name = f"hyb_{tag}.bin"
        hyb = os.path.join(self.cfg.donor_slot_dir, hyb_name)
        head_len = head_token_count(self.held["head"][:-4] + ".meta")
        t0 = time.perf_counter()
        try:
            wrapper = map_wrapper_for(self.cfg)
            p = subprocess.run(map_argv(self.cfg, wrapper, self.held["qs"], self.held["head"], head_len, ids_file, hyb),
                               capture_output=True, text=True, timeout=self.cfg.map_timeout_s)
        except subprocess.TimeoutExpired:
            raise HandoffFailed(f"the map timed out after {self.cfg.map_timeout_s:.0f} s") from None
        if p.returncode != 0:
            if p.returncode in (137, -9):   # SIGKILL: the memory cap's OOM stop (systemd scope) or an outside kill
                raise HandoffFailed("the map was killed (exit 137: its memory cap or the OOM killer)")
            last = (p.stderr or p.stdout or "").strip().splitlines()[-1:] or ["no message"]
            raise HandoffFailed(f"the map failed (exit {p.returncode}): {last[0][:300]}")
        try:
            p0 = int(json.loads(p.stdout.strip().splitlines()[-1])["P0"])
        except (ValueError, KeyError, IndexError, TypeError):
            raise HandoffFailed("the map gave no P0 (its answer line is not the conversion's stats)") from None
        if p0 < head_len:
            raise HandoffFailed(f"the map's P0 {p0} is inside the head ({head_len} tokens)")
        _log(f"map done in {time.perf_counter() - t0:.1f} s: {p.stdout.strip()[:300]}")
        self._donor_call("/v1/strata/adopt", {"file": hyb_name}, "the donor's ADOPT")
        self.held["rest"] = ses[p0 - head_len:]            # the session ids the hybrid does not hold: the donor reads them natively

    def _abort_hand_off(self, parked: bool) -> None:
        self._abort_host(parked)
        self.held = None

    def serve_donor(self, req: dict):
        """A donor request: hand the card over, then the donor's answer.  Returns (content type, iterator of byte lines).
        HandoffFailed before the answer starts (the server answers 502)."""
        if "strata_assistant_prefix" in req:       # refused before any step: the hand-off never maps caller-chosen text
            raise HandoffFailed('the donor request carries "strata_assistant_prefix": refused (the hand-off maps the saved '
                                "session itself; send the question as the last user turn)")
        last_user_text(req)                        # no user turn: refused before any step
        with self.cond:
            if not self.cond.wait_for(lambda: not self.writing, timeout=self.cfg.donor_timeout_s):
                raise HandoffFailed("the donor is still writing; try again when it has finished")
            if self.held is not None:
                self._hand_back(req)
            self._hand_off(req)
            self.writing = True
        try:
            self.host.monitor({"active": True, "phase": "write"})
            return self._open_stream(req)
        except BaseException:
            self._end_stream()
            raise

    def _open_stream(self, req: dict):
        body = json.dumps(donor_body(self.cfg, req)).encode()
        headers = {"Content-Type": "application/json"}
        if self.cfg.donor_key:
            headers["Authorization"] = "Bearer " + str(self.cfg.donor_key)
        r = urllib.request.Request(self.cfg.donor_url + "/v1/chat/completions", data=body, headers=headers)
        try:
            resp = urllib.request.urlopen(r, timeout=self.cfg.donor_timeout_s)
        except urllib.error.HTTPError as e:
            raise HandoffFailed(f"the donor refused the request: HTTP {e.code} {e.read(400).decode('utf-8', 'replace')}") from None
        except OSError as e:
            raise HandoffFailed(f"the donor did not answer the request ({type(e).__name__}: {e})") from None
        ctype = resp.headers.get("Content-Type") or "text/event-stream"

        sse = ctype.startswith("text/event-stream")

        def lines():
            seen_done = False
            try:
                with resp:
                    for line in resp:
                        seen_done = seen_done or b"[DONE]" in line
                        yield line
            except OSError as e:
                raise HandoffFailed(f"the donor ended the answer ({type(e).__name__}: {e})") from None
            finally:
                self._end_stream()
            if sse and not seen_done:          # a stream that closed before its [DONE] is a dead donor, not an answer
                raise HandoffFailed("the donor ended the answer before its end (no [DONE])")
        return ctype, lines()

    def _end_stream(self) -> None:
        self._pins_off()
        with self.cond:
            self.writing = False
            self.cond.notify_all()


class ServiceHost:
    """The host side on a Service (serve/server.py): the engine's own commands, through the service's FIFO.  The Service passes
    its engine, its FIFO, the FIFO wait and its prompt-ids and Monitor functions."""

    def __init__(self, engine, fifo: threading.Lock, wait_s: float, prompt_ids_fn, monitor_fn, unload_fn=None, load_fn=None):
        self.engine, self.fifo, self.wait_s = engine, fifo, wait_s
        self._prompt_ids, self._monitor = prompt_ids_fn, monitor_fn
        self._unload, self._load = unload_fn, load_fn          # the Service's own unload() / load() (serve/server.py)

    def unload(self) -> str:
        """The host's own unload (the function behind POST /unload): "unloaded", "not loaded" or "busy"."""
        if self._unload is None:
            raise HandoffFailed("the host has no unload (the step mode needs the Service's unload)")
        return self._unload()

    def load(self) -> str:
        """The host starts again (the function behind POST /load); a refused start raises."""
        if self._load is None:
            raise HandoffFailed("the host has no load (the step mode needs the Service's load)")
        self._load()
        return "loaded"

    def busy(self) -> bool:
        return self.fifo.locked()

    def stop(self) -> None:
        """STOP without the FIFO (the running request reads it and ends): the SAVE after it can take the FIFO."""
        try:
            self.engine._write_line("STOP")
        except (OSError, AttributeError) as e:
            raise HandoffFailed(f"the host engine did not take STOP ({e})") from None

    def _locked(self, fn):
        if not self.fifo.acquire(timeout=self.wait_s):
            raise HandoffFailed("the host is still busy with a request; try again when it has finished")
        try:
            return fn()
        finally:
            self.fifo.release()

    def save(self, path: str) -> dict:
        return self._locked(lambda: self.engine.session_file("save", path))

    def restore(self, path: str) -> dict:
        return self._locked(lambda: self.engine.session_file("restore", path))

    def park(self, unpark: bool) -> dict:
        return self._locked(lambda: self.engine.park(unpark))

    def ram(self, reserve_mib, release: bool = False) -> dict:
        return self._locked(lambda: self.engine.ram(reserve_mib, release=release))

    def prompt_ids(self, req: dict):
        return self._prompt_ids(req)

    def monitor(self, d: dict) -> None:
        self._monitor(d)
