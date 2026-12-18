"""serve/facts_file.py - the conversation memory's current facts as a tokens file the engine reads ("--facts PATH", docs/MEMORY.md).

The engine drafts from it (a stored fact is proposed when the text reproduces its start; the model verifies every token) and, when
"--facts-bias W" is given, adds W to the logit of the token a fact continues with where at least N tokens of it were reproduced.  The file is
rewritten when a note is added, edited or deleted; the engine reads it again between requests when its modification time is new.  Format
"STRFACT1": magic, vocabulary size (u32), separator id (u32), token count (u64), the ids (i32 each), an FNV-1a checksum (u64) of everything
after the magic.  Facts are separated by the separator, which no fact contains.  A vocabulary size of 0 means "the server's own tokenizer": the file is
rewritten at every server start, so it always matches the model that is loaded (the engine checks a non-zero size against its own).
"""
from __future__ import annotations

import os
import struct

MAGIC = b"STRFACT1"
FNV_BASIS = 1469598103934665603
FNV_PRIME = 1099511628211
MAX_FACT_TOKENS = 200        # a longer note is cut: the start of a fact is what the lookup matches
MAX_TOKENS = 100_000         # the engine's facts index holds 131,072


def fnv(data: bytes) -> int:
    h = FNV_BASIS
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def pack(facts: list[list[int]], vocab_tag: int, sep: int) -> bytes:
    """The bytes of a facts file for these token lists (each fact followed by `sep`)."""
    toks: list[int] = []
    for f in facts:
        f = [t for t in f[:MAX_FACT_TOKENS] if t >= 0 and (vocab_tag == 0 or t < vocab_tag) and t != sep]
        if len(f) < 4 or len(toks) + len(f) + 1 > MAX_TOKENS:
            continue
        toks.extend(f)
        toks.append(sep)
    body = struct.pack("<IIQ", vocab_tag, sep & 0xFFFFFFFF, len(toks)) + struct.pack(f"<{len(toks)}i", *toks)
    return MAGIC + body + struct.pack("<Q", fnv(body))


def write(path: str, facts: list[list[int]], vocab_tag: int, sep: int) -> bool:
    """Write the file atomically unless it already holds exactly these facts.  True when it was (re)written."""
    blob = pack(facts, vocab_tag, sep)
    try:
        if os.path.exists(path):
            with open(path, "rb") as f:
                if f.read() == blob:
                    return False
    except OSError:
        pass
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(blob)
    os.replace(tmp, path)
    return True


def read(path: str, vocab_tag: int) -> tuple[list[list[int]], int]:
    """(the facts, the separator id) of a file; ValueError for a bad one.  For tests and tools."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 32 or data[:8] != MAGIC:
        raise ValueError(f"{path} is not a facts file")
    tag, sep, n = struct.unpack_from("<IIQ", data, 8)
    if tag != 0 and tag != vocab_tag:
        raise ValueError(f"{path} is for another vocabulary")
    if 24 + 4 * n + 8 != len(data):
        raise ValueError(f"{path} is truncated")
    (want,) = struct.unpack_from("<Q", data, 24 + 4 * n)
    if fnv(data[8:24 + 4 * n]) != want:
        raise ValueError(f"{path} is damaged")
    toks = struct.unpack_from(f"<{n}i", data, 24)
    sep = struct.unpack("<i", struct.pack("<I", sep))[0]
    out, cur = [], []
    for t in toks:
        if t == sep:
            out.append(cur)
            cur = []
        else:
            cur.append(t)
    return out, sep


def facts_args(cfg: dict) -> list[str]:
    """The engine's "--facts PATH" (and "--facts-bias W", "--facts-bias-min N"): on whenever the config names a "memory_path", unless
    "memory_facts": false.  The file lives beside the notes.  "memory_facts_bias" (default 0: the facts only draft) and
    "memory_facts_bias_min" (default 4) are the optional bias."""
    if not cfg.get("memory_path") or cfg.get("memory_facts") is False:
        return []
    base = os.path.expanduser(str(cfg["memory_path"]))
    if cfg.get("cwd") and not os.path.isabs(base):
        base = os.path.join(str(cfg["cwd"]), base)
    out = ["--facts", os.path.join(os.path.abspath(base), "facts.bin")]
    b = cfg.get("memory_facts_bias")
    if b is not None:
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not 0 <= b <= 20:
            raise ValueError('"memory_facts_bias" must be a number from 0 to 20')
        if b > 0:
            out += ["--facts-bias", str(b)]
    m = cfg.get("memory_facts_bias_min")
    if m is not None:
        if isinstance(m, bool) or not isinstance(m, int) or m < 3 or m > 32:
            raise ValueError('"memory_facts_bias_min" must be a whole number from 3 to 32')
        out += ["--facts-bias-min", str(m)]
    return out
