"""capture.py - the capture record of the living model (docs/SPEC-capture.md): sections A and B on the server side, the bounded
ring of segment files and its one writer thread, and the hook the engine will call for its records C, D and E (a later step).

Opt-in: nothing here runs unless the config has capture on (STRATA_CAPTURE=1 in the environment, or "capture": true; settings()).
With it off no directory is made, no thread starts and nothing is written.

The request path only ever calls put_nowait on a bounded queue: a full queue DROPS the record and counts it ("K dropped" on the
request line), it never waits.  The writer thread does the rest - the conversation key, the regenerate tracking, the encoding and
the disk - so a request pays for one tuple.

Regenerate detection (B) is token-id equality only: two requests of one conversation (the same conversation key, the tokens up to
the third <|im_start|>) with equal prompt ids -> the earlier answer is "replaced"; the answer a later prompt contains (as a run of
ids) is "kept", and the kept/replaced pair is a preference pair.  Records hold token ids, never text.
"""
import array
import collections
import hashlib
import os
import queue
import shutil
import struct
import sys
import threading
import time
import uuid
import zlib

try:
    from .capture_format import decode_body, encode_header, encode_record, is_segment_name, segment_seq
    from .prompt_cache import conversation_len
except ImportError:          # imported as a top-level module (serve/ on sys.path, as server.py does)
    from capture_format import decode_body, encode_header, encode_record, is_segment_name, segment_seq
    from prompt_cache import conversation_len

DEFAULT_DIR = "/mnt/nvme/strata-data/capture"
DEFAULT_GIB = 4.0            # capture_gib: at most this many GiB, and never more than 1/16 of the drive's free space
DEFAULT_AGE_D = 14.0         # capture_max_age_d: a segment not written for longer goes (0: no age limit)
QUEUE_MAX = 256              # records waiting for the writer; a full queue drops the next one
MIN_SEG = 64 << 10           # a segment is an eighth of the ring, between these bounds
MAX_SEG = 64 << 20
SEG_PREFIX, SEG_SUFFIX = "seg-", ".cap"   # this writer's segments (the engine's are eng-<pid>-<seq>.cap)
ENGINE_KINDS = ("C", "D", "E")
CONVS_KEPT = 64              # regenerate tracking: conversations kept in memory, and answers kept per conversation
ANSWERS_KEPT = 16


def capture_dir(value, base: str | None = None) -> str:
    """The capture folder as one absolute path (relative to `base`, else the working directory), created private to this user.
    ValueError for anything else (the same rule as the slot save folder)."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("capture_path must be a directory path (a string)")
    if any(ord(c) < 32 for c in value):
        raise ValueError("capture_path must not contain control characters")
    path = os.path.abspath(os.path.join(base, value) if base and not os.path.isabs(value) else value)
    os.makedirs(path, mode=0o700, exist_ok=True)
    if not os.path.isdir(path):
        raise ValueError(f"capture_path {path} is not a directory")
    return path


def settings(cfg: dict, env) -> dict | None:
    """The capture settings, or None when capture is off (STRATA_CAPTURE unset and "capture" not true).  ValueError for a bad value."""
    on_cfg = cfg.get("capture", False)
    if not isinstance(on_cfg, bool):
        raise ValueError('config "capture" must be true or false')
    if not (on_cfg or env.get("STRATA_CAPTURE") == "1"):
        return None
    gib = cfg.get("capture_gib", DEFAULT_GIB)
    if isinstance(gib, bool) or not isinstance(gib, (int, float)) or gib <= 0:
        raise ValueError('config "capture_gib" must be a number of GiB above 0')
    age = cfg.get("capture_max_age_d", DEFAULT_AGE_D)
    if isinstance(age, bool) or not isinstance(age, (int, float)) or age < 0:
        raise ValueError('config "capture_max_age_d" must be a number of days (0: no age limit)')
    cp = cfg.get("capture_path")
    if isinstance(cp, str) and not cp.strip():
        cp = None                       # a blank capture_path counts as unset: the engine's own STRATA_CAPTURE_DIR stands
    return {"dir": capture_dir(cp or DEFAULT_DIR, cfg.get("cwd")), "gib": float(gib),
            "max_age_d": float(age)}


def _ids_contain(hay: bytes, needle: bytes) -> bool:
    """True when the id run `needle` occurs in `hay` (both native int32 bytes), aligned to whole ids.  Id equality only."""
    if not needle:
        return False
    i = hay.find(needle)
    while i != -1:
        if i % 4 == 0:
            return True
        i = hay.find(needle, i + 1)
    return False


class Regenerates:
    """B: regenerate detection within each conversation, kept in memory (the writer thread only).  Id equality only.

    A regenerate group is the answers to one prompt (equal prompt ids).  The group resolves when a later prompt in the same
    conversation starts with that prompt and is longer (the conversation went on): the kept answer is the member whose answer ids
    occur in the new prompt, else the latest member (a client replaces the answer shown with the new one, so going on keeps the
    last) - the raw answer often does not occur verbatim, because the chat template drops the thinking from history."""

    def __init__(self):
        self.convs: collections.OrderedDict[str, dict] = collections.OrderedDict()

    def observe(self, rid: str, conv: str | None, prompt_b: bytes, answer_b: bytes) -> list[dict]:
        """Events for one finished request: {"type": "replaced", "req", "by"} when this prompt equals an earlier one's, and
        {"type": "kept", "req", "over"} for each other member when a group resolves."""
        if conv is None:
            return []
        st = self.convs.pop(conv, None) or {"groups": collections.OrderedDict()}
        self.convs[conv] = st
        while len(self.convs) > CONVS_KEPT:
            self.convs.popitem(last=False)
        groups = st["groups"]
        events = []
        for digest in list(groups):
            g = groups[digest]
            if len(g["members"]) < 2 or len(prompt_b) <= len(g["prompt"]) or not prompt_b.startswith(g["prompt"]):
                continue
            kept = next((m for m in reversed(g["members"]) if _ids_contain(prompt_b, m["answer"])), g["members"][-1])
            for m in g["members"]:
                if m is not kept:
                    events.append({"type": "kept", "req": kept["req"], "over": m["req"], "conv": conv})
            del groups[digest]
        digest = hashlib.sha1(prompt_b).digest()
        me = {"req": rid, "answer": answer_b}
        g = groups.get(digest)
        if g is None:
            groups[digest] = {"prompt": prompt_b, "members": [me]}
            while len(groups) > ANSWERS_KEPT:
                groups.popitem(last=False)
        else:
            events.append({"type": "replaced", "req": g["members"][-1]["req"], "by": rid, "conv": conv})
            g["members"].append(me)
            del g["members"][:-ANSWERS_KEPT]
        return events


class Capture:
    """The ring and its writer.  `start=False` leaves the writer thread off (tests: the queue fills and drops)."""

    def __init__(self, directory: str, fingerprint: str, model: str = "", gib: float | None = DEFAULT_GIB,
                 max_age_d: float = DEFAULT_AGE_D, turn_id: int | None = None, queue_max: int = QUEUE_MAX,
                 start: bool = True, cap_bytes: int | None = None):
        self.dir = os.path.abspath(directory)
        self.fingerprint, self.model = fingerprint, model
        self.gib = gib
        self.max_age_s = float(max_age_d) * 86400.0
        self.turn_id = turn_id
        self.cap_bytes = cap_bytes              # tests: a fixed cap in place of the free-space rule
        self.session = uuid.uuid4().hex[:8]     # the request ids: <session>-<n>, unique across restarts
        self.lock = threading.Lock()
        self.written = 0                        # bytes appended to the ring since this process started
        self.dropped = 0                        # records not written: the queue was full, or a write failed or did not fit
        self.records = 0
        self.errors = 0
        self.regen = Regenerates()
        self.q: queue.Queue = queue.Queue(maxsize=queue_max)
        self._n = 0
        self._fd = None
        self._active = None
        self._active_size = 0
        self._seg_bytes = MIN_SEG
        self._thread = None
        os.makedirs(self.dir, mode=0o700, exist_ok=True)
        # owner-only, as the prompt cache's folder: makedirs does not change a folder that exists, and a file made with open() takes
        # the umask, so both are set here; segments of an earlier run are tightened too
        try:
            os.chmod(self.dir, 0o700)
            for seq, path, _, _ in self._segments():
                os.chmod(path, 0o600)
        except OSError:
            pass
        segs = self._segments()
        self._seq = (max(s[0] for s in segs) + 1) if segs else 1
        self._trim(reserve=0)                   # the age and size rules on what is already here
        if start:
            self.start()

    # ---- the ring on disk
    def _segments(self) -> list[tuple[int, str, int, float]]:
        """(seq, path, bytes, mtime) of every closed segment file in the folder (this writer's and the engine's), oldest first by
        mtime: the engine's files carry its own counter, so the name's order is not the time order."""
        out = []
        for name in os.listdir(self.dir):
            if not is_segment_name(name):
                continue
            path = os.path.join(self.dir, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            out.append((segment_seq(name), path, st.st_size, st.st_mtime))
        return sorted(out, key=lambda s: (s[3], s[1]))

    def _cap(self) -> int:
        """The ring's size limit now: capture_gib, and never more than an sixteenth of the drive's free space."""
        if self.cap_bytes is not None:
            return self.cap_bytes
        cap = shutil.disk_usage(self.dir).free // 16
        if self.gib:
            cap = min(cap, int(self.gib * (1 << 30)))
        return cap

    def _remove(self, path: str):
        try:
            os.remove(path)
        except OSError:
            pass

    def _trim(self, reserve: int):
        """Drops the segments past max_age_s, then the oldest until the closed ones plus `reserve` fit under the limit.  The segment
        being written is never touched (it is not in the closed list)."""
        cap = self._cap()
        now = time.time()
        closed = [s for s in self._segments() if s[1] != self._active]
        if self.max_age_s:
            kept = []
            for s in closed:
                if now - s[3] > self.max_age_s:
                    self._remove(s[1])
                else:
                    kept.append(s)
            closed = kept
        total = sum(s[2] for s in closed)
        for _, path, size, _ in closed:          # oldest first
            if total + reserve <= cap:
                break
            self._remove(path)
            total -= size

    def _write(self, data: bytes):
        view = memoryview(data)
        while view:
            n = os.write(self._fd, view)
            view = view[n:]
        self._active_size += len(data)
        with self.lock:
            self.written += len(data)

    def _close_segment(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def _rotate(self) -> bool:
        """Starts a new segment after trimming the ring so that it, too, fits under the limit.  False when the limit is below the
        smallest segment (the free space is gone): the record is then dropped."""
        self._close_segment()
        self._active = None
        cap = self._cap()
        if cap < MIN_SEG:
            return False
        seg = max(MIN_SEG, min(MAX_SEG, cap // 8))
        self._trim(reserve=seg)
        path = os.path.join(self.dir, f"{SEG_PREFIX}{self._seq:08d}{SEG_SUFFIX}")
        self._seq += 1
        self._fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
        self._active, self._seg_bytes, self._active_size = path, seg, 0
        self._write(encode_header(self.fingerprint, self.model or "", self._seq - 1, time.time()))
        return True

    def _append(self, rec: bytes) -> bool:
        if len(rec) + 4096 > MAX_SEG:            # no segment could hold it
            return False
        if self._fd is None or self._active_size + len(rec) > self._seg_bytes:
            if not self._rotate():
                return False
        if self._active_size + len(rec) > self._seg_bytes:
            return False
        self._write(rec)
        return True

    # ---- the writer thread
    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="capture-writer", daemon=True)
            self._thread.start()

    def _run(self):
        while True:
            item = self.q.get()
            try:
                if item is None:
                    return
                for rec in self._encode(item):
                    if self._append(rec):
                        with self.lock:
                            self.records += 1
                    else:
                        self._count_drop()
            except Exception as e:               # a record that fails is dropped and counted; the writer goes on
                with self.lock:
                    self.errors += 1
                self._count_drop()
                if self.errors == 1:
                    print(f"[strata] capture: a record was dropped ({e!r}); later ones are counted, not printed", flush=True)
            finally:
                self.q.task_done()

    def _new_id(self) -> str:
        self._n += 1
        return f"{self.session}-{self._n:08d}"

    def _encode(self, item) -> list[bytes]:
        """The records one queued item becomes (writer thread only: the conversation key, the regenerate events, the encoding)."""
        kind = item[0]
        if kind == "A":
            _, ids, answer, finish, extra = item
            rid = self._new_id()
            clen = conversation_len(ids, self.turn_id)
            conv = hashlib.sha1(array.array("i", ids[:clen]).tobytes()).hexdigest()[:16] if clen else None
            p, a = array.array("i", ids), array.array("i", answer)
            meta = {"req": rid, "t": round(time.time(), 3), "conv": conv, "conv_len": clen or 0, "finish": finish,
                    "n_prompt": len(ids), "n_answer": len(answer), **extra}
            out = [encode_record("A", meta, {"prompt": ("i4", p), "answer": ("i4", a)})]
            for e in self.regen.observe(rid, conv, p.tobytes(), a.tobytes()):
                out.append(encode_record("B", {**e, "t": round(time.time(), 3)}))
            return out
        if kind == "P":
            _, rid, chosen = item
            return [encode_record("B", {"type": "explicit", "req": rid, "chosen": chosen, "t": round(time.time(), 3)})]
        if kind == "E":
            _, ekind, meta, arrays = item
            return [encode_record(ekind, {"t": round(time.time(), 3), **meta}, arrays)]
        raise ValueError(f"unknown queue item {kind!r}")

    # ---- the request path (never waits)
    def _count_drop(self):
        with self.lock:
            self.dropped += 1

    def _submit(self, item) -> bool:
        try:
            self.q.put_nowait(item)
            return True
        except queue.Full:
            self._count_drop()
            return False

    def request(self, ids, answer, finish: str, done: dict) -> bool:
        """Record A for one finished engine pass: its prompt ids, the ids it generated, the finish reason and the engine's counters
        from the `done` event.  Returns False when the record was dropped (the queue was full)."""
        extra = {k: done[k] for k in ("completion_tokens", "reasoning_tokens", "reasoning_recoveries", "reused")
                 if isinstance(done.get(k), int) and not isinstance(done.get(k), bool)}
        return self._submit(("A", list(ids), list(answer), str(finish), extra))

    def add_preference(self, request_id: str, chosen: bool) -> bool:
        """B, explicit: a client's preference for a request ({"request": id, "chosen": true|false}), recorded as given."""
        return self._submit(("P", str(request_id), bool(chosen)))

    def add_engine_record(self, kind: str, meta: dict, arrays: dict | None = None) -> bool:
        """THE HOOK for the engine's records (SPEC sections C, D, E): kind "C", "D" or "E", a meta dict, and the arrays as
        {name: (dtype, array.array or bytes)} with dtype "i4", "f4" or "f2".  The arrays are queued as given: the caller must not change
        them afterwards (copy them first).  Returns False when the queue was full (the record is dropped and counted)."""
        if kind not in ENGINE_KINDS:
            raise ValueError(f"the engine's records are C, D or E, not {kind!r}")
        return self._submit(("E", kind, dict(meta), dict(arrays or {})))

    def status(self) -> str:
        """The request line's counter."""
        with self.lock:
            return f"capture: {self.written >> 10} KB written, {self.dropped} dropped"

    def close(self, timeout: float = 10.0):
        """Writes what is queued, then stops the writer and closes the segment (the server's shutdown, and the tests)."""
        if self._thread is not None:
            try:
                self.q.put(None, timeout=timeout)
            except queue.Full:
                pass
            self._thread.join(timeout)
            self._thread = None
        self._close_segment()


def print_started(c: Capture, gib, age):
    print(f"[strata] capture on: {c.dir} (at most {gib:g} GiB, segments unwritten for {age:g} days go); "
          "the records stay on this PC", file=sys.stdout, flush=True)


# ---- the engine's records (SPEC section E, cold-expert samples): the engine writes encoded frames to a pipe; this reads them
ACTIVE = None                 # the running Capture, set by the server at start (the reader hands records to it)
ENGINE_FRAME_MAX = 1 << 20    # a body larger than this is not one of ours (a torn or foreign stream): the reader stops


def engine_pipe():
    """A pipe for one engine process, as (read_fd, write_fd); the engine gets the write end as STRATA_CAPTURE_FD.  None when
    STRATA_CAPTURE is not 1 (the engine's own switch: with it unset the engine writes nothing and this makes no pipe)."""
    if os.environ.get("STRATA_CAPTURE") != "1":
        return None
    return os.pipe()


def read_engine_frames(fd: int, get_capture=None) -> int:
    """Reads the engine's frames from `fd` until EOF or a bad frame: each is "u32 body length | u32 crc32 | body" in
    capture_format's record layout.  Each whole record goes to `get_capture()`'s add_engine_record (dropped and not counted
    when that is None).  Returns the number of records handed on.  Closes `fd`."""
    taken = 0
    with os.fdopen(fd, "rb") as f:
        while True:
            head = f.read(8)
            if len(head) < 8:
                return taken
            n, crc = struct.unpack("<II", head)
            if n == 0 or n > ENGINE_FRAME_MAX:
                return taken
            body = f.read(n)
            if len(body) != n or zlib.crc32(body) != crc:
                return taken
            try:
                kind, meta, arrays = decode_body(body)
            except (ValueError, KeyError, IndexError, struct.error):
                return taken
            cap = get_capture() if get_capture is not None else None
            if cap is None or kind not in ENGINE_KINDS:
                continue
            # decode_body gives i4 arrays as array('i') and f2 arrays as bytes; the hook takes (dtype, data)
            typed = {name: (("i4" if data.typecode == "i" else "f4") if isinstance(data, array.array) else "f2", data)
                     for name, data in arrays.items()}
            cap.add_engine_record(kind, meta, typed)
            taken += 1
