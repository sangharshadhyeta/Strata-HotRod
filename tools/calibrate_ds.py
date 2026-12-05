"""Calibrate DeepSeek-V4.1-Flash on this PC: the learners' training, the prompt-read reader count and the drive-CPU switch.
Setup runs it by default after an install (--no-calibrate skips it); by hand: `tools/calibrate.py --engine dsv41 <config>`.
The map of the Qwen calibration and what is ported is docs/CALIBRATION-ds.md.

    python3 tools/calibrate.py --engine dsv41 <strata-ds41v.json> [--readers 8,16] [--no-train] [--no-readers] [--no-io-cpus]

Steps, in order: the learners train (one engine start, real answers until the prompt chunk settles; the learned files are copied
first and kept); the reader count is measured (DS4_READERS, A B B A legs, a fresh engine start each); the drive-CPU switch
(DS4_IO_CPUS=free) is measured against off at the chosen reader count. A value is written only when it wins. A value the person
set in the config's env is kept and not measured.

What is measured: DS4_READERS, the number of threads that read the experts a prompt streams from the drive. The engine reads
it when it starts, so every value is one engine start. The default is the engine's own (the PC's hardware threads, kept
within 8..32). The candidates are the nearest values of 8, 16 and 32 below and above that default (on a 12-thread PC: 8 and 16).

What is NOT touched: the prompt chunk (prefill-chunk.txt: it must already be settled on this PC, else the calibration refuses),
the RAM floor (ram-reserve.json), and every answer-changing setting (stand-ins, skip, mask, learners). The learned files of the
pack are put back after every leg, so each leg starts from the same state and the learners do not move during the measurements.

How a value wins: each candidate is measured in alternated legs, default-candidate-candidate-default (A B B A), each leg a fresh
engine start that reads the same long and short prompts at temperature 0. The read speed is the GB/s of the engine's
`ds4 prompt stream` lines for the two long prompts. The decode speed is the tok/s after `generated in ... ms (` of the
`maya ds4 serve:` line. A candidate is kept only when its read speed beats the default by more than the run-to-run noise
measured from the repeated arms (the spread of the two A legs and of the two B legs, and at least MIN_GAIN), every B leg is
faster than the mean of the A legs, the answers (the token ids of a fixed probe prompt, the same text in every leg) are the
same in every leg, no measured prompt was read from a cache, and decode has not fallen below the default by more than its noise.
Otherwise the default stays and the config is not written.

The config is written only when a candidate wins: env DS4_READERS is set, a backup of the config is kept beside it, and the
measurement is recorded under "tuned" -> "ds4_readers". Nothing else in the config changes.

Refused before any engine starts: a server running on the config's port, a DeepSeek engine already running, a prompt chunk that
is not settled, or a config that is not DeepSeek's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

MIN_GAIN = 0.03                       # a candidate must beat the default by at least this much (the floor under the noise)
READER_GRID = (8, 16, 32)             # the values the candidates are taken from
READER_CAP = (8, 32)                  # the engine's own default is min(32, max(8, hardware threads))
MAX_NEW = 64                          # answer tokens per measured prompt
PROBE_MAX_NEW = 32
LONG_TOKENS = (2048, 4096)            # the two long prompts per leg (the read speed is decided on these)
SMALL_MAX = 64 << 20                  # the pack's files at most this big are learned state or small data: snapshotted and restored
BODY_DOC = "DEEPSEEK41.md"            # the text the prompts are cut from (a fixed file of this repository)
PROBE_TEXT = "What is 17 times 23? Answer with the number only."
SHORT_TEXTS = ("Name three rivers in Europe and the sea each one reaches.",
               "Give a one-line definition of a hash table.")
FRAME_OPEN = "<｜begin▁of▁sentence｜><｜User｜>"   # the chat frame of tools/dsv41/smoke.py's PROMPT
TAIL = "<｜Assistant｜></think>"
DECODE_PREFIX = "maya ds4 serve: prompt "      # the engine's line after each answer: prompt read, then generated in ... ms (tok/s)
STREAM_PREFIX = "ds4 prompt stream,"           # the engine's line per prompt read through the drive: GB and GB/s


class RestoreError(RuntimeError):
    """The learned files could not be put back: the run stops, and the work folder with the snapshot is kept."""


# ------------------------------------------------------------------------------------------------ the engine's lines
def parse_decode_line(line: str) -> dict | None:
    """`maya ds4 serve: prompt N tokens = R reused + M read in P ms (X tok/s), G generated in D ms (T tok/s); ...`
    Parsed by its fixed prefix and by the words around the numbers (str.split); the answer's text is never read."""
    if not line.startswith(DECODE_PREFIX):
        return None
    t = line.split()
    try:
        i = t.index("reused")                 # "= R reused + M read in P ms (X tok/s),"
        j = t.index("generated")              # "G generated in D ms (T tok/s);"
        return {"reused": int(t[i - 1]), "read": int(t[i + 2]), "prompt_ms": float(t[i + 5]),
                "generated": int(t[j - 1]), "gen_ms": float(t[j + 2]), "decode_tok_s": float(t[j + 4].lstrip("("))}
    except (ValueError, IndexError):
        return None


def parse_stream_line(line: str) -> dict | None:
    """`ds4 prompt stream, CUDA0: N tokens in M ms; ... (G GB, S GB/s: ...)`: one device's read of one prompt."""
    if not line.startswith(STREAM_PREFIX):
        return None
    t = line.split()
    try:
        n = t.index("tokens")                 # "N tokens in M ms;"
        k = t.index("GB/s:")                  # "(G GB, S GB/s:"
        return {"tokens": int(t[n - 1]), "ms": float(t[n + 2]), "gb": float(t[k - 3].lstrip("(")),
                "gbs": float(t[k - 1])}
    except (ValueError, IndexError):
        return None


def read_rate(stream: list[dict]) -> float | None:
    """GB a second over the device lines of one prompt (the bytes streamed from the drive / the time they took)."""
    ms = sum(s["ms"] for s in stream)
    return sum(s["gb"] for s in stream) / (ms / 1000.0) if stream and ms > 0 else None


IO_PREFIX = "ds4: DS4_IO_CPUS=free:"           # the engine's start line for the read threads' placement (see parse_io_line)


def parse_io_line(line: str) -> dict | None:
    """`ds4: DS4_IO_CPUS=free: N of M read threads (...) on CPUs ..., off the lane's K` -> {"moved": N, "threads": M};
    `ds4: DS4_IO_CPUS=free: no CPU is left beside the lane's (K): ...` -> {"moved": 0, "threads": None}. Parsed by its fixed
    prefix and the words around the numbers."""
    if not line.startswith(IO_PREFIX):
        return None
    t = line.split()
    try:
        if t[2] == "no":
            return {"moved": 0, "threads": None}
        return {"moved": int(t[2]), "threads": int(t[4])}
    except (ValueError, IndexError):
        return None


def io_placement(log: Path) -> dict | None:
    """The engine's DS4_IO_CPUS placement line from a leg's log; None when it printed none (the switch was not on)."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = None
    for line in text.splitlines():
        found = parse_io_line(line) or found
    return found


# ------------------------------------------------------------------------------------------------ choosing the value
def default_readers(cpus: int | None = None) -> int:
    """The engine's own DS4_READERS when the variable is not set (ds4_model.cu: hardware threads kept within 8..32)."""
    n = cpus or os.cpu_count() or READER_CAP[0]
    return min(READER_CAP[1], max(READER_CAP[0], n))


def neighbours(base: int, grid=READER_GRID) -> list[int]:
    """The nearest grid values below and above `base` (one of each at most)."""
    below = [g for g in grid if g < base]
    above = [g for g in grid if g > base]
    out = []
    if below:
        out.append(max(below))
    if above:
        out.append(min(above))
    return out


def spread(xs: list[float]) -> float:
    """The run-to-run noise of the repeated legs of one arm: (max - min) / mean. 0 with fewer than two legs."""
    if len(xs) < 2 or statistics.mean(xs) <= 0:
        return 0.0
    return (max(xs) - min(xs)) / statistics.mean(xs)


def arbitrate(a: list[dict], b: list[dict], min_gain: float = MIN_GAIN) -> dict:
    """Whether the candidate arm `b` beats the default arm `a`. Each arm is a list of leg results with the keys read,
    decode, probe and reused. Adopted only when all of these hold: the read gain is above the noise of the repeated arms and
    above min_gain; every B leg is faster than the mean of the A legs; the probe answers are identical in every leg; no
    measured prompt was read from a cache; the decode speed has not fallen below the default by more than its noise."""
    out = {"adopt": False, "reason": ""}
    legs = list(a) + list(b)
    if not a or not b or any(x.get("read") is None for x in legs):
        out["reason"] = "no prompt-stream line in every leg: the drive reads were not measured (the expert streaming is off here)"
        return out
    probes = {x.get("probe") for x in legs}
    if None in probes:
        out["reason"] = "a leg has no probe answer: the answers cannot be compared"
        return out
    if len(probes) > 1:
        out["reason"] = "the answers differ between the legs: a reader count must not change an answer"
        return out
    if any(x.get("reused") for x in legs):
        out["reason"] = "a measured prompt was read from a cache: the legs are not comparable"
        return out
    ar = [x["read"] for x in a]
    br = [x["read"] for x in b]
    gain = statistics.mean(br) / statistics.mean(ar) - 1.0
    noise = max(spread(ar), spread(br))
    floor = max(noise, min_gain)
    out.update(gain=round(gain, 4), noise=round(noise, 4), floor=round(floor, 4),
               read_default=[round(x, 3) for x in ar], read_candidate=[round(x, 3) for x in br])
    if gain <= floor:
        out["reason"] = f"read gain {gain * 100:+.1f}% is not above the noise and floor ({floor * 100:.1f}%)"
        return out
    if min(br) <= statistics.mean(ar):
        out["reason"] = "not every candidate leg read faster than the default's mean"
        return out
    ad = [x.get("decode") for x in a]
    bd = [x.get("decode") for x in b]
    if None in ad or None in bd:
        out["reason"] = "a leg has no decode figure"
        return out
    dgain = statistics.mean(bd) / statistics.mean(ad) - 1.0
    dfloor = max(spread(ad), spread(bd), min_gain)
    out["decode_gain"] = round(dgain, 4)
    if dgain < -dfloor:
        out["reason"] = f"decode {dgain * 100:+.1f}% is slower than the noise allows ({dfloor * 100:.1f}%)"
        return out
    out.update(adopt=True, reason=f"read {gain * 100:+.1f}% above the noise ({floor * 100:.1f}%)")
    return out


# ------------------------------------------------------------------------------------------------ refusals
def chunk_settled(pack: Path) -> bool:
    """The engine has settled this PC's prompt chunk: a row of prefill-chunk.txt with settled = 1 (its second-last word)."""
    try:
        text = (pack / "prefill-chunk.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return any(len(line.split()) >= 3 and line.split()[-2] == "1" for line in text.splitlines())


def standin_settled(pack: Path) -> bool:
    """The stand-in tuner has settled: a "settled 1" line in <pack>/standin-tune.txt (written by the engine's save, 5 Dec)."""
    try:
        text = (pack / "standin-tune.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return any(len(line.split()) == 2 and line.split()[0] == "settled" and line.split()[1] == "1" for line in text.splitlines())


def server_up(port, host: str = "127.0.0.1", timeout: float = 1.0) -> bool:
    try:
        socket.create_connection((host, int(port)), timeout=timeout).close()
        return True
    except (OSError, ValueError, TypeError):
        return False


def engine_procs(exe: str, proc_root: str = "/proc") -> list[int]:
    """Processes running this engine executable with --serve (Linux; [] where there is no /proc), not this one."""
    want, found, me = os.path.basename(exe), [], os.getpid()
    try:
        names = os.listdir(proc_root)
    except OSError:
        return []
    for name in names:
        if not name.isdigit() or int(name) == me:
            continue
        try:
            with open(os.path.join(proc_root, name, "cmdline"), "rb") as f:
                argv = f.read().split(b"\0")
        except OSError:
            continue
        if len(argv) > 1 and b"--serve" in argv and os.path.basename(argv[0].decode("utf-8", "replace")) == want:
            found.append(int(name))
    return found


def refusal(cfg: dict, proc_root: str = "/proc") -> str | None:
    """The one clear reason the calibration does not run now, or None."""
    port = cfg.get("port")
    if port and server_up(port):
        return (f"not calibrated: a server is running on port {port}. The calibration starts its own engine and would share "
                "the graphics cards and the memory with it. Stop that server, then run this again.")
    pids = engine_procs(str(cfg["exe"]), proc_root) if cfg.get("exe") else []
    if pids:
        return ("not calibrated: a DeepSeek engine is already running (pid " + ", ".join(map(str, pids)) + "). "
                "Stop it, then run this again.")
    return None


def is_deepseek(cfg: dict) -> bool:
    """A DeepSeek config: its arch says so (setup writes "deepseek41"). A config with no arch is DeepSeek only when its pack is a
    DeepSeek pack (the pack's ds4.txt, which the DeepSeek engine reads). Qwen's configs also carry --pack, so --pack alone is not it."""
    arch = cfg.get("arch")
    if arch:
        return arch == "deepseek41"
    args = [str(a) for a in cfg.get("args") or []]
    if "--pack" not in args or args.index("--pack") + 1 >= len(args):
        return False
    return (Path(args[args.index("--pack") + 1]) / "ds4.txt").is_file()


def plan(saved: dict | None, *, hip: bool = False, no_calibrate: bool = False) -> str:
    """What an install does about the DeepSeek tuning for this PC and model (`saved`: the result kept under this PC's key, or
    None). "reuse": the saved result is applied and nothing is measured. A new key has no saved result, so it is measured again
    ("measure"), unless the install was asked not to tune ("skip"). The same key never runs the search again. --no-start does not
    skip it: the tuning starts and stops its own engine before the install returns (the launcher's installs use --no-start)."""
    if saved is not None:
        return "reuse"
    if hip or no_calibrate:
        return "skip"
    return "measure"


# the calibrated engine variables: the env name, and the name of its record under the config's "tuned"
READERS_ENV, READERS_REC = "DS4_READERS", "ds4_readers"
IO_ENV, IO_REC, IO_ON = "DS4_IO_CPUS", "ds4_io_cpus", "free"
SAVED_ENV = ((READERS_ENV, READERS_REC), (IO_ENV, IO_REC))


def hand_set(cfg: dict, env_name: str = READERS_ENV, record: str = READERS_REC) -> str | None:
    """The value of `env_name` the person set in the config's env by hand, or None. A value the calibration wrote (its record
    under "tuned" -> `record` has the same value) is the calibration's, not the person's, and is measured again when asked."""
    value = str((cfg.get("env") or {}).get(env_name) or "").strip()
    if not value:
        return None
    rec = (cfg.get("tuned") or {}).get(record) or {}
    return None if str(rec.get("value")) == value else value


def saved_env(saved: dict | None) -> dict:
    """The engine variables a saved per-PC result gives a config: the reader count and the drive-CPU switch it found (a value
    is absent when the default was kept)."""
    env = (saved or {}).get("env") or {}
    return {name: str(env[name]) for name, _rec in SAVED_ENV if env.get(name)}


def saved_records(saved: dict | None, key: str | None) -> dict:
    """The config's "tuned" records for a saved per-PC result, so a reused value is known as the calibration's (not a hand setting)."""
    date = (saved or {}).get("date")
    return {rec: {"value": int(v) if v.isdigit() else v, "key": key, "date": date}
            for name, rec in SAVED_ENV for v in [saved_env(saved).get(name)] if v}


# ------------------------------------------------------------------------------------------------ learned state
def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _small_files(pack: Path) -> list[Path]:
    return [p for p in sorted(pack.iterdir()) if p.is_file() and p.stat().st_size <= SMALL_MAX]


def snapshot_learned(pack: Path, store: Path) -> dict[str, str]:
    """Copy the pack's small files (the learned state and the small data beside it) into `store`; name -> sha256."""
    store.mkdir(parents=True, exist_ok=True)
    snap = {}
    for p in _small_files(pack):
        shutil.copy2(p, store / p.name)
        snap[p.name] = _sha(p)
    return snap


def restore_learned(pack: Path, store: Path, snap: dict[str, str], quarantine: Path) -> list[str]:
    """Put the pack's learned files back as the snapshot had them: a changed file is copied back, a missing one restored,
    a file the leg created is moved to `quarantine` (moved, not deleted). Returns what was put back or moved."""
    done = []
    for p in _small_files(pack):
        if p.name not in snap:
            quarantine.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(quarantine / p.name))
            done.append("moved aside " + p.name)
        elif _sha(p) != snap[p.name]:
            tmp = p.with_name(p.name + ".cal-tmp")
            shutil.copy2(store / p.name, tmp)
            os.replace(tmp, p)
            done.append("restored " + p.name)
    for name in snap:
        if not (pack / name).exists():
            shutil.copy2(store / name, pack / name)
            done.append("restored missing " + name)
    return done


# ------------------------------------------------------------------------------------------------ the config
def keep_or_clean(work: Path, say=print) -> None:
    """Remove the run's own copies and logs. A file a leg made, and moved aside into a quarantine folder (restore_learned), is
    learned state: it is kept in its folder, and the work folder with it. Only then is the work folder removed."""
    moved = [p for p in work.rglob("*") if p.is_file() and p.parent.name in ("quarantine", "quarantine-final")]
    if moved:
        say(f"  {len(moved)} file(s) the engine made during the legs are kept, moved aside (not deleted), in {work}")
        return
    shutil.rmtree(work, ignore_errors=True)


def write_tuned(cfg_path: Path, env_values: dict, records: dict) -> Path:
    """The calibrated engine variables in the config's env (the rest unchanged), each record under "tuned", and a backup beside
    the config. `env_values`: {ENV: value}; `records`: {tuned name: record}."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    backup = cfg_path.with_name(cfg_path.name + ".bak-before-ds-cal-" + time.strftime("%Y%m%d-%H%M%S"))
    shutil.copy2(cfg_path, backup)
    env = dict(cfg.get("env") or {})
    env.update({k: str(v) for k, v in env_values.items()})
    cfg["env"] = env
    tuned = cfg.setdefault("tuned", {})
    for name, rec in records.items():
        tuned[name] = {**rec, "date": time.strftime("%Y-%m-%d")}
    tmp = cfg_path.with_name(cfg_path.name + ".cal-tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, cfg_path)
    return backup


def write_readers(cfg_path: Path, value: int, record: dict) -> Path:
    """DS4_READERS in the config's env (the rest unchanged), a backup beside it, the record under "tuned"."""
    return write_tuned(cfg_path, {READERS_ENV: value}, {READERS_REC: {**record, "value": value}})


# ------------------------------------------------------------------------------------------------ the measurement
def load_tokenizer(cfg: dict, pack: Path):
    """The DeepSeek tokenizer: the config's "tokenizer" folder, else the pack's own (as tools/dsv41/smoke.py reads it)."""
    import strata_tokenizer as ST
    tpath = Path(cfg["tokenizer"]) if cfg.get("tokenizer") else pack / "tokenizer"
    vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tpath / "token_type.json").read_text())
    try:
        tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tcfg = {}
    return ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)


def build_prompts(tok, leg_no: int) -> list[dict]:
    """The fixed prompts of one leg. Each measured prompt starts with this leg's own header, so no prompt is the same as one
    of another leg; the probe has no header (the same text in every leg), so its answer can be compared across legs."""
    body = (ROOT / "docs" / BODY_DOC).read_text(encoding="utf-8", errors="replace")
    body_ids = tok.encode(body, parse_special=False) or [0]

    def framed(header: str, content: list[int]) -> list[int]:
        return tok.encode(FRAME_OPEN + header, parse_special=True) + content + tok.encode(TAIL, parse_special=True)

    def cut(n: int) -> list[int]:
        return (body_ids * (n // len(body_ids) + 1))[:n]

    prompts = [{"kind": "warm", "ids": framed(f"[read calibration {leg_no} warm-up] ", cut(512)), "max_new": 8}]
    for n in LONG_TOKENS:
        prompts.append({"kind": "long", "ids": framed(f"[read calibration {leg_no}.{n}] ", cut(n)), "max_new": MAX_NEW})
    for k, q in enumerate(SHORT_TEXTS):
        prompts.append({"kind": "short", "ids": framed(f"[read calibration {leg_no}.s{k}] {q}", []), "max_new": MAX_NEW})
    prompts.append({"kind": "probe", "ids": tok.encode(FRAME_OPEN + PROBE_TEXT + TAIL, parse_special=True),
                    "max_new": PROBE_MAX_NEW})
    return prompts


def wait_lines(log: Path, mark: int, timeout: float = 20.0) -> tuple[list[dict], dict | None]:
    """The stream lines and the decode line the engine wrote to its log after byte `mark`. The decode line is printed a
    moment after the DONE line, so this waits for it (up to `timeout`)."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with open(log, "rb") as f:
                f.seek(mark)
                text = f.read().decode("utf-8", "replace")
        except OSError:
            text = ""
        lines = text.splitlines()
        dec = None
        for line in lines:
            dec = parse_decode_line(line) or dec
        if dec is not None or time.monotonic() > deadline:
            return [s for s in (parse_stream_line(x) for x in lines) if s], dec
        time.sleep(0.2)


def run_leg(SRV, CAL, cfg: dict, pack: Path, value: int | None, leg_no: int, tok, store: Path, snap: dict,
            work: Path, say, extra_env: dict | None = None) -> dict:
    """One engine start with DS4_READERS = value (None: the config's own value, or the engine's default), the fixed prompts,
    the stop, then the learned files put back. `extra_env`: more engine variables for this leg (the feature's arm). A failed
    put-back raises RestoreError."""
    leg = work / f"leg{leg_no}"
    leg.mkdir(parents=True, exist_ok=True)
    log = leg / "engine.log"
    env = SRV.child_env(cfg)
    env["STRATA_KEEP_LEFTOVERS"] = "1"                   # never end another engine of this executable (the server's start does)
    env["DS4_FLOW_STATS"] = "1"                          # the engine's "ds4 prompt stream" line is the rate measured: printed without --verbose too
    env["STRATA_DS4_SLOT_DIR"] = str(leg / "slots")      # a fresh folder: none of the user's sessions, nothing carries between legs
    if value is not None:
        env["DS4_READERS"] = str(value)
    env.update(extra_env or {})
    eng = None
    measured = []
    try:
        SRV.apply_ready_timeout(cfg)
        SRV.StrataEngine.silence_s = SRV.engine_silence_s(cfg)
        eng = SRV.StrataEngine(cfg["exe"], SRV.engine_args(cfg), cwd=cfg.get("cwd"), log=str(log), env=env)
        cancel = threading.Event()
        for p in build_prompts(tok, leg_no):
            mark = os.path.getsize(log) if log.exists() else 0
            toks = [t for t in eng.generate(p["ids"], p["max_new"], {"temperature": 0}, cancel) if t is not None]
            if p["kind"] == "warm":
                continue
            streams, dec = wait_lines(log, mark)
            if dec is None:
                raise RuntimeError(f"no decode line for the {p['kind']} prompt")
            probe = hashlib.sha256(",".join(map(str, toks)).encode()).hexdigest()[:16] if p["kind"] == "probe" else None
            measured.append({"kind": p["kind"], "stream": streams, "dec": dec, "probe": probe})
    finally:
        if eng is not None:
            CAL.close(eng)                               # QUIT: the engine saves what it learned, then exits
        try:
            restored = restore_learned(pack, store, snap, leg / "quarantine")
        except OSError as e:
            raise RestoreError(f"the learned files of {pack} could not be put back after leg {leg_no} ({e}); "
                               f"the snapshot is in {store}") from e
        if restored:
            say(f"      learned files put back after the leg: {', '.join(restored)}")
    longs = [m for m in measured if m["kind"] == "long"]
    rates = [read_rate(m["stream"]) for m in longs]
    read = None if (not longs or any(r is None for r in rates)) else statistics.mean(rates)
    real = [m for m in measured if m["kind"] != "probe"]
    gen = sum(m["dec"]["generated"] for m in real)
    gen_ms = sum(m["dec"]["gen_ms"] for m in real)
    probe = next((m["probe"] for m in measured if m["kind"] == "probe"), None)
    return {"value": value, "read": read, "decode": (gen / (gen_ms / 1000.0)) if gen_ms > 0 else None,
            "probe": probe, "reused": max([m["dec"]["reused"] for m in real] or [0]),
            "rates": [round(r, 3) if r is not None else None for r in rates], "io": io_placement(log)}


# ------------------------------------------------------------------------------------------------ the learners' training (5 Dec)
TRAIN_MIN_ROUNDS = 2                            # a training run answers at least this many rounds, even when the chunk settles sooner
TRAIN_MAX_ROUNDS = 40                           # ... and stops after this many rounds
TRAIN_MAX_SECONDS = 25 * 60                     # ... or after this long (the same cap as the Qwen burst)
TRAIN_MAX_NEW = 256                             # answer tokens per training prompt: long enough for the learners' windows
TRAIN_LONG = 4096                               # the training's long prompt, in tokens
BACKUP_PREFIX = "learned-before-calibration-"   # the copy of the pack's learned files taken before a training run (kept)


def train_prompts(tok, n: int, body_ids: list[int]) -> list[list[int]]:
    """One round of training prompts: a long one cut from the docs' text and the short questions. Each has this round's own
    header, so no answer is read from a cache."""
    def framed(header: str, content: list[int]) -> list[int]:
        return tok.encode(FRAME_OPEN + header, parse_special=True) + content + tok.encode(TAIL, parse_special=True)

    cut = (body_ids * (TRAIN_LONG // len(body_ids) + 1))[:TRAIN_LONG]
    return [framed(f"[learning round {n}] ", cut)] + [framed(f"[learning round {n}.s{k}] {q}", [])
                                                      for k, q in enumerate(SHORT_TEXTS)]


def train_learners(cfg: dict, pack: Path, work: Path, tok, *, say=print, start_engine=None, clock=time.monotonic,
                   stamp: str | None = None) -> dict:
    """The learners train on this PC. One engine start with the learners on (STRATA_LA_LEARN=1) answers real prompts until the
    prompt chunk is settled (and at least TRAIN_MIN_ROUNDS rounds ran), or a cap is reached; then QUIT, which saves the learned
    files (the look-ahead learner's file and the stand-in tuner's). First the pack's small files are copied into
    <pack>/learned-before-calibration-<stamp>/, and that copy is KEPT: training changes the learned files on purpose, and nothing
    is deleted. The learned files are not put back afterwards. `start_engine(cfg, env, log)` is for the tests."""
    import calibrate as CAL                              # close(): QUIT, then wait for the exit
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    backup = pack / (BACKUP_PREFIX + stamp)
    snap = snapshot_learned(pack, backup)
    say(f"DeepSeek learners: training on this PC. The pack's {len(snap)} small files are copied to {backup.name} first and kept.")
    tdir = work / "train"
    tdir.mkdir(parents=True, exist_ok=True)
    log = tdir / "engine.log"
    # STRATA_STANDIN_BURST: the stand-in tuner's calibration burst (shorter budget tests; it settles after its last tests kept the base)
    env = {"STRATA_KEEP_LEFTOVERS": "1", "STRATA_DS4_SLOT_DIR": str(tdir / "slots"), "STRATA_LA_LEARN": "1",
           "STRATA_STANDIN_BURST": "1"}
    if start_engine is None:
        import serve.server as SRV                       # child_env, engine_args, StrataEngine: the server's own start

        def start_engine(cfg, env, log):
            SRV.apply_ready_timeout(cfg)
            SRV.StrataEngine.silence_s = SRV.engine_silence_s(cfg)
            e = SRV.child_env(cfg)
            e.update(env)
            return SRV.StrataEngine(cfg["exe"], SRV.engine_args(cfg), cwd=cfg.get("cwd"), log=str(log), env=e)
    t0 = clock()
    try:
        eng = start_engine(cfg, env, log)
    except Exception as e:                               # noqa: BLE001 - a failed start: the learners keep what they had
        why = str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__
        say(f"  the training engine did not start: {why}; the learners keep what they had")
        return {"rounds": 0, "stop": "the engine did not start", "changed": [], "backup": backup.name, "seconds": 0,
                "settled": chunk_settled(pack)}
    body = (ROOT / "docs" / BODY_DOC).read_text(encoding="utf-8", errors="replace")
    body_ids = tok.encode(body, parse_special=False) or [0]
    rounds, stop, cancel = 0, f"the round cap ({TRAIN_MAX_ROUNDS})", threading.Event()
    try:
        while rounds < TRAIN_MAX_ROUNDS:
            if clock() - t0 >= TRAIN_MAX_SECONDS:
                stop = f"the time cap ({TRAIN_MAX_SECONDS // 60} min)"
                break
            rounds += 1
            for ids in train_prompts(tok, rounds, body_ids):
                for _ in eng.generate(ids, TRAIN_MAX_NEW, {"temperature": 0}, cancel):
                    pass
            settled = chunk_settled(pack)
            tuned = standin_settled(pack)
            if rounds % 4 == 0 or (settled and tuned and rounds >= TRAIN_MIN_ROUNDS):
                say(f"  learning round {rounds}: the prompt chunk is {'settled' if settled else 'not settled yet'}, "
                    f"the stand-in tuner is {'settled' if tuned else 'not settled yet'}")
            if settled and tuned and rounds >= TRAIN_MIN_ROUNDS:
                stop = "the prompt chunk and the stand-in tuner settled"
                break
    except Exception as e:                               # noqa: BLE001 - the engine ended early: its learned files still save
        why = str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__
        stop = f"the training stopped early: {why}"
    finally:
        CAL.close(eng)                                   # QUIT: the engine saves what it learned, then exits
    changed = [n for n in snap if (pack / n).is_file() and _sha(pack / n) != snap[n]]
    changed += [p.name for p in _small_files(pack) if p.name not in snap]
    out = {"rounds": rounds, "stop": stop, "seconds": round(clock() - t0), "changed": changed, "backup": backup.name,
           "settled": chunk_settled(pack)}
    say(f"DeepSeek learners trained: {rounds} rounds, stop: {stop}; saved: {', '.join(changed) or 'nothing changed'}")
    return out


def ab_legs(SRV, CAL, cfg: dict, pack: Path, tok, store: Path, snap: dict, work: Path, say, leg_no: int, *,
            a_value: int | None, b_value: int | None, b_env: dict | None, a_label: str, b_label: str,
            stop_if_no_move: bool = False) -> tuple[dict, str | None, int]:
    """The arms of one comparison in the order A B B A: arm A is `a_value` (no extra env), arm B is `b_value` with `b_env`. Returns
    ({"A": [legs], "B": [legs]}, note or None, the last leg number). A leg that fails is the arm's note (the candidate loses).
    With stop_if_no_move, an arm B whose engine moved no read thread (DS4_IO_CPUS: no CPU is left) ends the comparison: it can
    only tie."""
    arms, note = {"A": [], "B": []}, None
    for arm, value, extra in (("A", a_value, None), ("B", b_value, b_env), ("B", b_value, b_env), ("A", a_value, None)):
        leg_no += 1
        label = b_label if arm == "B" else a_label
        say(f"  leg {leg_no}: {label} ...")
        try:
            res = run_leg(SRV, CAL, cfg, pack, value, leg_no, tok, store, snap, work, say, extra_env=extra)
        except RestoreError:
            raise
        except Exception as e:                           # noqa: BLE001 - a leg that fails is that candidate losing
            note = f"leg {leg_no} ({label}) failed: {str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__}"
            say(f"    {note}")
            break
        arms[arm].append(res)
        say(f"    read {res['read'] and round(res['read'], 3)} GB/s, decode "
            f"{res['decode'] and round(res['decode'], 2)} tok/s, reused {res['reused']}"
            + (f", read threads moved: {res['io']['moved']}" if res.get("io") else ""))
        if arm == "B" and stop_if_no_move and res.get("io") is not None and res["io"]["moved"] == 0:
            note = "DS4_IO_CPUS=free moved no read thread on this PC (no CPU is left beside the lane): nothing to measure"
            say(f"    {note}")
            break
    return arms, note, leg_no


def run(cfg_path: Path, *, say=print, candidates: list[int] | None = None, key: str | None = None,
        train: bool = True, readers: bool = True, features: bool = True, write: bool = True) -> dict:
    """`write=False`: measure only; the values and their records come back in "env" and "tuned" and the config is not changed
    (the desktop app's review writes them, 5 Dec)."""
    """Measure on this PC and write DS4_READERS into the config only when a candidate wins. `key` is the PC-and-model key
    (setup's hardware_key) the result is recorded under; setup keeps the per-PC result under the same key.
    Returns {"settings": {}, "env": {...}, "report": {...}}, or {"refused": "why", "settings": {}} before any engine starts."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    if not is_deepseek(cfg):
        msg = "not calibrated: this config is not a DeepSeek one (tools/calibrate.py runs the other engines)"
        say(msg)
        return {"refused": msg, "settings": {}}
    why = refusal(cfg)
    if why:
        say(why)
        return {"refused": why, "settings": {}}
    args = [str(a) for a in cfg.get("args") or []]
    if "--pack" not in args:
        msg = "not calibrated: the config's args have no --pack"
        say(msg)
        return {"refused": msg, "settings": {}}
    pack = Path(args[args.index("--pack") + 1])
    work = cfg_path.parent / (".ds-cal-" + time.strftime("%Y%m%d-%H%M%S"))
    tok, trained = None, None
    if train:                                            # the learners train first: their real answers also settle the prompt chunk
        tok = load_tokenizer(cfg, pack)
        trained = train_learners(cfg, pack, work, tok, say=say)
    if not chunk_settled(pack):
        msg = ("not calibrated: this PC's prompt chunk is not settled yet (prefill-chunk.txt in the pack has no settled row). "
               "The engine settles it on real prompts: the training does that when it runs; this calibration does not touch it.")
        say(msg)
        shutil.rmtree(work, ignore_errors=True)
        return {"refused": msg, "settings": {}, "trained": trained}
    by_hand = hand_set(cfg)                              # DS4_READERS the person set in the config's env
    by_hand_io = hand_set(cfg, IO_ENV, IO_REC)           # DS4_IO_CPUS the person set in the config's env
    if by_hand:
        say(f"DeepSeek reader count: DS4_READERS {by_hand} is set in the config's env by hand, so it is not measured "
            "(remove it from env to measure again).")
    if by_hand_io:
        say(f"DeepSeek drive-CPU switch: DS4_IO_CPUS {by_hand_io} is set in the config's env by hand, so it is not measured "
            "(remove it from env to measure again).")
    do_readers = readers and not by_hand
    do_io = features and not by_hand_io
    env_value = str((cfg.get("env") or {}).get(READERS_ENV) or "").strip()
    base = int(env_value) if env_value.isdigit() else default_readers()
    cands = [c for c in (candidates or neighbours(base)) if c != base] if do_readers else []
    if do_readers and not cands:
        msg = f"nothing to compare: no reader count near {base} is in the grid {READER_GRID}"
        say(msg)
        return {"refused": msg, "settings": {}}
    if not (cands or do_io):
        shutil.rmtree(work, ignore_errors=True)          # our own logs; the learned files are kept where they are
        return {"settings": {}, "env": {}, "report": {"trained": trained, "hand_set": by_hand or by_hand_io}}

    import calibrate as CAL                              # close(): QUIT, then wait for the exit
    import serve.server as SRV                           # child_env, engine_args, StrataEngine: the server's own start
    if tok is None:
        tok = load_tokenizer(cfg, pack)
    store = work / "learned"
    snap = snapshot_learned(pack, store)
    say(f"DeepSeek read calibration: DS4_READERS {base} (this config's or the engine's default), candidates "
        f"{', '.join(map(str, cands)) or 'none'}; {len(snap)} small files of the pack are put back after every leg.")
    say("  Each leg starts the engine (a load of minutes); the PC is busy meanwhile.")
    verdicts, legs_by, leg_no = {}, {}, 0
    report = {"default": base, "candidates": cands, "verdicts": verdicts, "legs": {}, "trained": trained}
    for c in cands:
        arms, note, leg_no = ab_legs(SRV, CAL, cfg, pack, tok, store, snap, work, say, leg_no,
                                     a_value=None, b_value=c, b_env=None,
                                     a_label=f"the default {base}", b_label=f"DS4_READERS {c}")
        if note or len(arms["A"]) < 2 or len(arms["B"]) < 2:
            verdicts[c] = {"adopt": False, "reason": note or "the legs did not all run"}
        else:
            verdicts[c] = arbitrate(arms["A"], arms["B"])
            legs_by[c] = arms
        say(f"  DS4_READERS {c} vs the default {base}: " +
            ("kept (" + verdicts[c]["reason"] + ")" if not verdicts[c]["adopt"] else "wins (" + verdicts[c]["reason"] + ")"))
    wins = [c for c, v in verdicts.items() if v["adopt"]]
    best = max(wins, key=lambda c: verdicts[c]["gain"]) if wins else None
    # the drive-CPU switch (DS4_IO_CPUS=free, the feature step): off against free, both with the reader count that won (or the
    # config's own). Opt-in: kept only when it wins by the same rule. The engine's placement line shows whether it moved a thread.
    io_verdict = None
    if do_io:
        say(f"DeepSeek drive-CPU switch: DS4_IO_CPUS=free against off, DS4_READERS "
            f"{best if best is not None else 'as configured'} in both arms.")
        arms, note, leg_no = ab_legs(SRV, CAL, cfg, pack, tok, store, snap, work, say, leg_no,
                                     a_value=best, b_value=best, b_env={IO_ENV: IO_ON},
                                     a_label="DS4_IO_CPUS off", b_label="DS4_IO_CPUS free", stop_if_no_move=True)
        if note or len(arms["A"]) < 2 or len(arms["B"]) < 2:
            io_verdict = {"adopt": False, "reason": note or "the legs did not all run"}
        else:
            io_verdict = arbitrate(arms["A"], arms["B"])
            legs_by["io"] = arms
        report["io_cpus"] = io_verdict
        say("  DS4_IO_CPUS free vs off: " +
            ("kept (" + io_verdict["reason"] + ")" if not io_verdict["adopt"] else "wins (" + io_verdict["reason"] + ")"))
    final = restore_learned(pack, store, snap, work / "quarantine-final")
    if final:
        say(f"  learned files put back at the end: {', '.join(final)}")
    report["legs"] = {str(k): v for k, v in legs_by.items()}
    env_values, records = {}, {}
    if best is not None:
        env_values[READERS_ENV] = str(best)
        records[READERS_REC] = {"value": best, "default": base, "gain": verdicts[best]["gain"],
                                "noise": verdicts[best]["noise"], "key": key}
    if io_verdict is not None and io_verdict["adopt"]:
        env_values[IO_ENV] = IO_ON
        records[IO_REC] = {"value": IO_ON, "gain": io_verdict["gain"], "noise": io_verdict["noise"], "key": key}
    if env_values and write:
        backup = write_tuned(cfg_path, env_values, records)
        report["written"] = str(backup)
        say("Written: " + ", ".join(f"{k}={v}" for k, v in env_values.items()) + f" in {cfg_path.name} (backup {backup.name}).")
    elif env_values:                                   # measured, not written: the desktop app's review and apply write it (5 Dec)
        say("Measured, not written: " + ", ".join(f"{k}={v}" for k, v in env_values.items()) + " (the review applies it).")
    else:
        say(f"Kept the defaults: DS4_READERS {base} and DS4_IO_CPUS off stay; the config is not changed.")
    keep_or_clean(work, say)                           # our own copies and logs; the pack is back to its snapshot
    # the values are engine variables (env): setup writes them into the config's env and the per-PC record (see write_tuned)
    return {"settings": {}, "env": env_values, "tuned": records, "report": report}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="calibrate.py --engine dsv41")
    ap.add_argument("config", help="the DeepSeek run config (strata-ds41v.json)")
    ap.add_argument("--readers", help="candidate reader counts, comma separated (default: the grid values next to the default)")
    ap.add_argument("--no-train", action="store_true", help="do not train the learners on this PC (the reader count only)")
    ap.add_argument("--no-readers", action="store_true", help="do not measure the reader count (the learners' training only)")
    ap.add_argument("--no-io-cpus", action="store_true", help="do not measure DS4_IO_CPUS=free (the drive-CPU switch, opt-in)")
    a = ap.parse_args(argv)
    cands = [int(x) for x in a.readers.split(",")] if a.readers else None
    try:
        res = run(Path(a.config), candidates=cands, train=not a.no_train, readers=not a.no_readers,
                  features=not a.no_io_cpus)
    except RestoreError as e:
        print(f"not finished: {e}", flush=True)
        return 2
    return 1 if res.get("refused") else 0


if __name__ == "__main__":
    sys.exit(main())
