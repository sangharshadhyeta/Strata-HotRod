"""token_history.py - the token history file ("STRSFX02" append log) from the Python side.

The engine (spec/suffix_drafter.cpp) keeps the tokens of every request it has served in one small file: a header (8-byte magic, a
version, the model's vocabulary size, so another model's file is refused), then records: a count, that many int32 token ids, an FNV-1a
checksum of the record.  It is what the repeat drafter looks phrases up in, and it is the tokens-only tier of the prompt cache: the big
part of a prompt cache entry is the model's state (about 15 KB a token), the tokens are 4 bytes a token, so the tokens are kept for good
while the state of an old session is dropped.  A saved session helps only a prompt that CONTINUES it, and the client sends the whole
prompt again, so the tokens alone do not make an old session reusable; they feed the drafter.

This module reads and writes the same format (for a one-time backfill of sessions saved before the history existed) and derives the file's
name from the prompt cache folder.

    python -m serve.token_history backfill PROMPT_CACHE_DIR HISTORY_FILE VOCAB_SIZE
"""
from __future__ import annotations

import json
import os
import struct
import sys

MAGIC1 = b"STRSFX01"
MAGIC2 = b"STRSFX02"
_FNV_BASIS = 1469598103934665603
_FNV_PRIME = 1099511628211
_MASK = 0xFFFFFFFFFFFFFFFF


def fnv(data: bytes, h: int = _FNV_BASIS) -> int:
    for b in data:
        h = ((h ^ b) * _FNV_PRIME) & _MASK
    return h


def _record(tokens: list[int]) -> bytes:
    n = struct.pack("<I", len(tokens))
    body = struct.pack(f"<{len(tokens)}i", *tokens)
    return n + body + struct.pack("<Q", fnv(body, fnv(n)))


def read_history(path: str, vocab_tag: int) -> tuple[list[int], str]:
    """The tokens of a history file (either version) and a note ('' when the file is clean).  ValueError for a file that is not a history
    file or is made for another vocabulary.  A damaged or half-written last record is dropped and noted."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 16 or data[:8] not in (MAGIC1, MAGIC2):
        raise ValueError(f"{path} is not a token history file")
    ver, tag = struct.unpack_from("<II", data, 8)
    if tag != vocab_tag:
        raise ValueError(f"{path} is for another vocabulary ({tag}, this model has {vocab_tag})")
    toks: list[int] = []
    if data[:8] == MAGIC1:
        (n,) = struct.unpack_from("<Q", data, 16)
        body = data[24:24 + 4 * n]
        (sum_,) = struct.unpack_from("<Q", data, 24 + 4 * n)
        h = fnv(MAGIC1)
        h = fnv(struct.pack("<II", ver, tag), h)
        h = fnv(struct.pack("<Q", n), h)
        if fnv(body, h) != sum_:
            raise ValueError(f"{path} is damaged")
        return list(struct.unpack(f"<{n}i", body)), "first-version file"
    off, note = 16, ""
    while off < len(data):
        if off + 4 > len(data):
            note = "a half-written last record was dropped"
            break
        (n,) = struct.unpack_from("<I", data, off)
        end = off + 4 + 4 * n + 8
        if end > len(data):
            note = "a half-written last record was dropped"
            break
        body = data[off + 4:off + 4 + 4 * n]
        (sum_,) = struct.unpack_from("<Q", data, end - 8)
        if fnv(body, fnv(data[off:off + 4])) != sum_:
            note = "a damaged last record was dropped"
            break
        toks.extend(struct.unpack(f"<{n}i", body))
        off = end
    return toks, note


def write_history(path: str, vocab_tag: int, tokens: list[int]) -> None:
    """The whole history as a new file, atomically (one record)."""
    blob = MAGIC2 + struct.pack("<II", 2, vocab_tag) + (_record(tokens) if tokens else b"")
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, path)


def history_path_for(cfg: dict) -> str | None:
    """Either setting saves tokens: the config's "suffix_history" when it names a file, else - when the prompt cache is on - a file next to the
    prompt cache folder ("<folder>.tokens").  "token_history": false turns the derived file off."""
    p = cfg.get("suffix_history")
    if isinstance(p, str) and p.strip():
        return p
    if cfg.get("token_history") is False:
        return None
    pc = cfg.get("prompt_cache_path")
    if isinstance(pc, str) and pc.strip():
        base = cfg.get("cwd")
        path = pc if os.path.isabs(pc) or not base else os.path.join(base, pc)
        return os.path.normpath(path).rstrip("/") + ".tokens"
    return None


def backfill(cache_dir: str, history: str, vocab_tag: int) -> str:
    """Add the tokens of the sessions saved in a prompt cache folder to the history file, those it does not hold yet (an exact
    contiguous copy is skipped).  A first-version file is rewritten as the current version.  Returns one line."""
    toks, note = ([], "") if not os.path.exists(history) else read_history(history, vocab_tag)
    blob = struct.pack(f"<{len(toks)}i", *toks) if toks else b""
    added = skipped = 0
    new: list[list[int]] = []
    for name in sorted(os.listdir(cache_dir)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(cache_dir, name), encoding="utf-8") as f:
                meta = json.load(f)
            t = [int(x) for x in meta["tokens"]]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if not t or any(x < 0 or x >= vocab_tag for x in t):
            continue
        eb = struct.pack(f"<{len(t)}i", *t)
        if eb in blob or any(eb in struct.pack(f"<{len(o)}i", *o) for o in new):
            skipped += 1
            continue
        new.append(t)
        added += len(t)
    write_history(history, vocab_tag, toks + [x for t in new for x in t])
    return f"token history {history}: {len(toks)} tokens kept{' (' + note + ')' if note else ''}, {added} tokens added from {len(new)} sessions, {skipped} already held"


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "backfill":
        print(backfill(sys.argv[2], sys.argv[3], int(sys.argv[4])))
    else:
        print(__doc__)
        sys.exit(2)
